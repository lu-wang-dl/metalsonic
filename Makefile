# Supertonic Metal Engine — Mac M1 native inference
# Intentionally narrow: Supertonic TTS only, Metal only, no external runtime.

CC      = clang
OBJC    = clang
CFLAGS  = -O2 -Wall -Wextra -std=c11 -DACCELERATE_NEW_LAPACK
OCFLAGS = -O2 -Wall -Wextra -std=c11 -fobjc-arc
LDFLAGS = -framework Metal -framework MetalPerformanceShaders \
          -framework Foundation -framework Accelerate -lm

# Metal compiler — requires Xcode (not just CommandLineTools)
XCODE_DEV = /Applications/Xcode.app/Contents/Developer
METALC    = DEVELOPER_DIR=$(XCODE_DEV) xcrun -sdk macosx metal
METALLINK = DEVELOPER_DIR=$(XCODE_DEV) xcrun -sdk macosx metallib
METALFLAGS = -std=metal3.0 -O2

SRC_C   = main.c engine.c pipeline.c text.c denoise2.c
SRC_M   = metal.m
OBJS    = $(SRC_C:.c=.o) $(SRC_M:.m=.o)
LIB_C   = engine.c pipeline.c text.c denoise2.c
LIB_M   = metal.m
LIB_OBJS = $(LIB_C:.c=.lo) $(LIB_M:.m=.lo)
LIB     = ops.metallib
DYLIB   = libsupertonic.dylib
TARGET  = supertonic

.PHONY: all clean convert lib

all: $(TARGET) $(LIB)

lib: $(DYLIB)

$(TARGET): $(OBJS) $(LIB)
	$(OBJC) $(OCFLAGS) -o $@ $(OBJS) $(LDFLAGS)

%.o: %.c engine.h text.h metal.h supertonic.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.m engine.h metal.h supertonic.h
	$(OBJC) $(OCFLAGS) -c $< -o $@

# Shared library (position-independent)
%.lo: %.c engine.h text.h metal.h supertonic.h
	$(CC) $(CFLAGS) -fPIC -Dmain=_st_main_unused -c $< -o $@

%.lo: %.m engine.h metal.h supertonic.h
	$(OBJC) $(OCFLAGS) -fPIC -c $< -o $@

$(DYLIB): $(LIB_OBJS) main.lo $(LIB)
	$(OBJC) $(OCFLAGS) -dynamiclib -o $@ $(LIB_OBJS) main.lo $(LDFLAGS)

ops.air: ops.metal
	$(METALC) $(METALFLAGS) -c $< -o $@

$(LIB): ops.air
	$(METALLINK) $< -o $@

convert:
	python3 convert.py

clean:
	rm -f $(TARGET) $(OBJS) $(LIB_OBJS) main.lo ops.air $(LIB) $(DYLIB) *.stbin
