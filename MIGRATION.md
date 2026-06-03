# ONNX → Native Metal Migration Guide

Step-by-step playbook for migrating an ONNX model to a self-contained Metal inference engine on Mac M1/M2/M3. Based on the Supertonic TTS migration in this repo.

## Phase 1: Model Analysis

### 1.1 Inspect the ONNX models
```python
import onnx, onnxruntime as ort

model = onnx.load("model.onnx")
# List all weight tensors with shapes
for init in model.graph.initializer:
    print(f"{init.name}: {list(init.dims)} dtype={init.data_type}")

# List inputs/outputs
sess = ort.InferenceSession("model.onnx")
for inp in sess.get_inputs():
    print(f"Input: {inp.name} {inp.type} {inp.shape}")
for out in sess.get_outputs():
    print(f"Output: {out.name} {out.type} {out.shape}")
```

### 1.2 Profile to find bottlenecks
Before migrating, know where time is spent. Use InferScope's profiler:
```bash
uv run inferscope run -c config.json --profile
```
Focus Metal optimization on the stages that dominate. In Supertonic:
- Denoiser (vector_estimator): 92% of inference
- Vocoder: 7%
- Everything else: <1%

### 1.3 Catalog the operators
Map each ONNX model to the primitive ops it uses:
- **ConvNeXt blocks**: depthwise conv1d → layernorm → pointwise up → GELU → pointwise down → residual add
- **Multi-head attention**: Q/K/V projections → optional RoPE → scaled dot-product → softmax → value aggregation
- **Linear layers**: matmul + bias
- **Elementwise**: add, multiply, mask

Most TTS/diffusion models reduce to 5-8 kernel types.

## Phase 2: Weight Extraction

### 2.1 Create a binary weight format
Design a simple format the C engine can mmap directly:
```
Header: magic(4B) + version(4B) + num_tensors(4B)
Index:  [name_len(4B) + name + ndim(4B) + shape(ndim*8B) + dtype(4B) + offset(8B) + size(8B)] * N
Data:   raw float32 tensors, 64-byte aligned
```

Key design decisions:
- **mmap, don't malloc**: weights are read-only, let the OS page them
- **64-byte alignment**: matches Metal buffer alignment requirements
- **float32 throughout**: simplifies the engine, convert at extraction time

### 2.2 Write the converter
```python
# Pseudocode — see convert.py for full implementation
weights = {}
for init in onnx_model.graph.initializer:
    arr = np.frombuffer(init.raw_data, dtype=map_dtype(init.data_type))
    weights[init.name] = arr.reshape(init.dims).astype(np.float32)
write_stbin("model.stbin", weights)
```

### 2.3 Validate tensor names
ONNX tensor names can be opaque (`onnx::MatMul_3390`). Map them to your engine's struct fields. Print all names during conversion and create a mapping table.

## Phase 3: CPU Reference Implementation

### 3.1 Implement core ops on CPU first
Before touching Metal, write plain C implementations using Accelerate:
```c
void st_conv1d(float *out, const float *in, const float *weight, ...);
void st_layernorm(float *out, const float *in, const float *weight, ...);
void st_gelu(float *out, const float *in, int n);
void st_linear(float *out, const float *in, const float *weight, ...);  // use cblas_sgemm
void st_attention_forward(float *out, const float *q, const float *k, const float *v, ...);
```

### 3.2 Validate against ONNX runtime
For each op, feed the same input to both your C implementation and onnxruntime, compare outputs:
```python
# Run one layer in onnxruntime
sess = ort.InferenceSession("model.onnx")
ort_out = sess.run(None, inputs)

# Run same layer in C (via ctypes or subprocess)
c_out = run_c_layer(inputs)

# Compare
assert np.allclose(ort_out, c_out, atol=1e-4)
```

### 3.3 Build the full pipeline on CPU
Wire up the complete inference pipeline using CPU ops. Get it producing correct output before optimizing.

## Phase 4: Metal Compute Shaders

### 4.1 Shader design principles
- **One kernel per op type**, parameterized via constant buffers
- **2D grids** for conv/linear (output_dim × sequence_length)
- **1D grids** for elementwise ops and per-row operations (softmax, layernorm)
- **Shared memory (MTLResourceStorageModeShared)**: M1 unified memory means zero-copy between CPU/GPU

### 4.2 Critical kernels to optimize

**Depthwise Conv1D** (ConvNeXt's inner loop):
```metal
kernel void conv1d_depthwise_kernel(
    device float *out, device const float *in,
    device const float *weight, device const float *bias,
    constant ConvParams &p, uint2 gid [[thread_position_in_grid]])
{
    int t = gid.x, ch = gid.y;
    float sum = bias[ch];
    for (int k = 0; k < p.kernel_size; k++) {
        int in_t = t - p.pad + k * p.dilation;
        if (in_t >= 0 && in_t < p.length)
            sum += in[ch * p.length + in_t] * weight[ch * p.kernel_size + k];
    }
    out[ch * p.length + t] = sum;
}
```

**GELU** (appears after every pointwise-up):
```metal
kernel void gelu_kernel(device float *out, device const float *in,
                        constant ElemParams &p, uint gid [[thread_position_in_grid]])
{
    float x = in[gid];
    float t = tanh(0.7978845608f * (x + 0.044715f * x * x * x));
    out[gid] = 0.5f * x * (1.0f + t);
}
```

**Rotary Position Embeddings** (for attention in the denoiser):
```metal
kernel void rope_kernel(device float *x, constant RopeParams &p,
                        uint2 gid [[thread_position_in_grid]])
{
    int d_half = gid.x, pos = gid.y % p.seq_len, h = gid.y / p.seq_len;
    float freq = p.inv_scale / pow(p.base, float(d_half * 2) / float(p.head_dim));
    float theta = float(pos) * freq;
    int idx = h * p.seq_len * p.head_dim + pos * p.head_dim + d_half * 2;
    float x0 = x[idx], x1 = x[idx + 1];
    x[idx]     = x0 * cos(theta) - x1 * sin(theta);
    x[idx + 1] = x0 * sin(theta) + x1 * cos(theta);
}
```

### 4.3 Command buffer strategy
- Batch small kernels into one command buffer per pipeline stage
- Commit and wait only at stage boundaries (not per-kernel)
- For the denoiser loop: one command buffer per step, commit at each step

### 4.4 Build system
```makefile
METALC = DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun -sdk macosx metal
ops.air: ops.metal
    $(METALC) -std=metal3.0 -O2 -c $< -o $@
ops.metallib: ops.air
    $(METALLINK) $< -o $@
```

Note: Metal compiler requires full Xcode install, not just CommandLineTools. If `metal` is missing, run:
```bash
/Applications/Xcode.app/Contents/Developer/usr/bin/xcodebuild -downloadComponent MetalToolchain
```

## Phase 5: Optimization

### 5.1 M1-specific tuning
- **Threadgroup sizes**: M1 max is 1024 threads/threadgroup, 32KB threadgroup memory
- **SIMD width**: 32 on M1 GPU. Align work to multiples of 32
- **Float4 vectorization**: Use `float4` loads in inner loops for 4x bandwidth
- **Threadgroup memory**: Cache frequently-accessed weights in threadgroup memory for conv kernels

### 5.2 Memory bandwidth optimization
M1 Max has 400GB/s memory bandwidth. For memory-bound ops:
- Fuse sequential elementwise ops (e.g., layernorm + scale + shift in one kernel)
- Fuse residual add with the ConvNeXt output
- Avoid temporary allocations — reuse activation buffers

### 5.3 Kernel fusion opportunities
```
ConvNeXt fused kernel:
  depthwise_conv → layernorm → pointwise_up → gelu → pointwise_down → residual_add
  = 6 separate kernels → 1 fused kernel (eliminates 5 global memory round-trips)
```

### 5.4 Quantization (optional)
- Float16: halves memory, ~2x throughput on M1 GPU (native fp16 ALUs)
- Int8: ConvNeXt weights quantize well, 4x memory reduction
- Mixed precision: keep attention in fp32, quantize ConvNeXt to fp16

## Phase 6: Validation

### 6.1 Numerical accuracy
Compare full-pipeline output against ONNX runtime:
```bash
# Generate reference output
python3 reference.py --input "Hello" --output ref.npy

# Generate Metal output
./engine --input "Hello" --output metal.npy

# Compare
python3 -c "
import numpy as np
ref = np.load('ref.npy')
metal = np.load('metal.npy')
print(f'Max diff: {np.max(np.abs(ref - metal)):.6f}')
print(f'RMSE: {np.sqrt(np.mean((ref - metal)**2)):.6f}')
"
```

Target: max absolute error < 1e-3 for float32 pipeline.

### 6.2 Performance benchmarks
Compare against ONNX runtime on the same hardware:
```bash
# ONNX baseline
uv run inferscope run -c config.json --profile -n 10

# Metal engine
./engine --bench --steps 8 -n 10 "Test sentence."
```

Expected speedups on M1:
- Memory-bound ops (elementwise, layernorm): 1-2x (limited by bandwidth)
- Compute-bound ops (conv, matmul, attention): 3-10x (GPU parallelism)
- Overall pipeline: 2-5x (depends on model architecture)

## Common Pitfalls

1. **ONNX tensor naming**: Names may be auto-generated (`onnx::MatMul_3390`) instead of meaningful. Map them carefully during conversion.

2. **Padding conventions**: ONNX conv uses explicit padding; Metal kernels need to compute "same" padding from kernel size and dilation.

3. **Data layout**: ONNX is typically NCHW/NCL; make sure your Metal kernels match (channels-first for conv1d means `[C, L]`).

4. **LayerNorm dimension**: In ConvNeXt, layernorm is applied over the channel dimension, which requires transposing `[C, L] → [L, C]` before norm.

5. **Metal command buffer lifetime**: Don't hold command buffers open too long — commit per stage to avoid GPU stalls.

6. **xcode-select**: If `xcode-select -p` points to CommandLineTools, use `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` for Metal compilation.
