# build with ROCm 7.x
HIPCC ?= /opt/rocm/bin/hipcc
ARCH  ?= $(shell /opt/rocm/bin/rocminfo 2>/dev/null | grep -m1 gfx | awk '{print $$2}')
CXXFLAGS ?= -O3 -fopenmp -Wall -Wextra
ifneq ($(ARCH),)
CXXFLAGS += --offload-arch=$(ARCH)
endif

dedispersion: dedispersion.cpp
	$(HIPCC) $(CXXFLAGS) -o $@ $<

test: dedispersion
	OMP_NUM_THREADS=32 ./dedispersion

clean:
	$(RM) dedispersion

.PHONY: test clean
