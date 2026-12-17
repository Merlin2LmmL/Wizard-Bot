MPY_DIR ?= $(HOME)/micropython
MOD = wbm
SRC = shim/wbm.c
ARCH = armv6m
LINK_RUNTIME = 1

# NET=file.bin builds with that net instead of the piece-square tables
ifdef NET
FEATURES = --features nnue
endif

RUSTLIB = target/thumbv6m-none-eabi/release/libwbm_engine.a
MPY_LD_FLAGS += -l $(RUSTLIB)

.DEFAULT_GOAL := module

include $(MPY_DIR)/py/dynruntime.mk

# mpy_ld links every prerequisite, so the Rust library can't be one
module:
	WBM_NET=$(abspath $(NET)) RUSTFLAGS="-C relocation-model=pic" cargo rustc --release --lib --target thumbv6m-none-eabi --crate-type staticlib $(FEATURES)
	rm -f $(BUILD)/$(MOD).native.mpy $(MOD).mpy
	$(MAKE) all
.PHONY: module
