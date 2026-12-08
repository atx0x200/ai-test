# From scalar C to HMX on the Hexagon v75 cDSP: one numbered lesson per file.
#
#   make 00-hello-run              run lesson 00 on the cDSP, print output.txt
#   make 01-scalar-gemm-arm-run    the same source built with gcc for the ARM side
#   make 04-hmx-gemm-run DEFS="-DM=256 -DK=2048"     compile-time sizes/options
#   make lessons                   build every lesson (no run)
#
# Lessons are rebuilt on every run, so a changed DEFS always takes effect.

SDK = $(PWD)/../Hexagon_SDK/6.6.0.0
CC  = $(SDK)/tools/HEXAGON_Tools/19.0.07/Tools/bin/hexagon-clang
export LPATH = $(SDK)/rtos/qurt/computev75/lib/pic
export CPATH = $(SDK)/rtos/qurt/computev75/include/qurt:$(SDK)/incs:$(SDK)/incs/stddef
export DSP_LIBRARY_PATH = .

LESSONS = 00-hello 01-scalar-gemm 02-hvx-basics 03-hmx-tile 04-hmx-gemm \
          05-clinpack-ir 05-clinpack-hmx 06-dma

# What each lesson may use. The scalar lessons are built WITHOUT -mhvx, so
# clang cannot auto-vectorize them and hexkit.h leaves out its HVX/HMX parts.
SCALAR = -mv75
HVX    = -mv75 -mhvx -mhvx-ieee-fp
HMX    = $(HVX) -mhmx
ARCH_00-hello         = $(SCALAR)
ARCH_01-scalar-gemm   = $(SCALAR)
ARCH_02-hvx-basics    = $(HVX)
ARCH_03-hmx-tile      = $(HMX)
ARCH_04-hmx-gemm      = $(HMX)
ARCH_05-clinpack-ir   = $(SCALAR)
ARCH_05-clinpack-hmx  = $(HMX)
ARCH_06-dma           = $(HVX)
ARCH_lesson-template  = $(HMX)

# User DMA (hexdma.h) wraps the SDK's userdma library, compiled from the SDK
# install (this repository contains none of its code). Lessons listed here
# get its include paths and source.
UDMA        = $(SDK)/addons/compute/libs/userdma/utils_lib
DMA_LESSONS = 06-dma
dma_flags   = $(if $(filter $*,$(DMA_LESSONS)),-I$(UDMA)/api -I$(UDMA)/inc $(UDMA)/src/dma_utils.c)

# Default compile-time options. 05-clinpack-hmx: -DDD = the HPL-MxP diagonally
# dominant matrix (FP16 is not accurate enough for clinpack's random one);
# pass DEFS="-DN=2048 -DNB=128" etc. to override (add -DDD yourself then).
DEFS ?=
DEFS_05-clinpack-hmx ?= -DDD
defs = $(if $(DEFS),$(DEFS),$(DEFS_$*))

RUN = ./run_main_on_hexagon 3 $< unsigned_pd=1 stack_size=0x50000

.PHONY: lessons check qaic-check grader-sums html clean links FORCE
lessons: $(LESSONS:%=%.so)

%.so: %.c hexkit.h FORCE
	$(CC) -O2 -shared -fpic $(ARCH_$*) $(defs) $< $(dma_flags) -o $@ -Wl,-L$(LPATH) -lqurt

%-run: %.so
	rm -f output.txt
	$(RUN)
	cat output.txt

# The same source built natively for the ARM (Linux) side, for comparison.
# hexkit.h then provides only logging, timing and FP16 helpers.
%-arm: %.c hexkit.h FORCE
	gcc -O2 $(defs) $< -o $@ -lm

%-arm-run: %-arm
	rm -f output.txt
	./$<
	cat output.txt

# Regression check: every lesson on the cDSP, the ARM builds, then lesson 0
# once more to prove the cDSP is still healthy (HMX power and locks were
# released).  A lesson passes when its output contains "Done (0 failures)".
# Logs go to check-logs/.
ARM_LESSONS   = 01-scalar-gemm 05-clinpack-ir 05-clinpack-hmx
CHECK_TIMEOUT ?= 300
check:
	@mkdir -p check-logs; fail=""; \
	for t in $(LESSONS:%=%-run) lesson-template-run $(ARM_LESSONS:%=%-arm-run) 00-hello-run; do \
	  printf '%-26s ' $$t; \
	  log=check-logs/$$t.txt; \
	  timeout $(CHECK_TIMEOUT) $(MAKE) -s $$t > $$log 2>&1; rc=$$?; \
	  if grep -q '^Done (0 failures)' $$log; then echo ok; \
	  elif [ $$rc = 124 ]; then echo "TIMEOUT ($(CHECK_TIMEOUT) s)"; fail="$$fail $$t"; \
	  else echo FAIL; fail="$$fail $$t"; fi; \
	done; \
	if [ -n "$$fail" ]; then echo "FAILED:$$fail  (see check-logs/)"; exit 1; fi; \
	echo "all passed"

# qaic, the FastRPC IDL compiler (needed from challenge 5 on).  The SDK ships
# only an x86-64 qaic; on the board (aarch64) it has to be built from source.
QAIC_DIR ?= $(abspath $(PWD)/../QAIC)
QAIC     ?= $(firstword $(shell command -v qaic 2>/dev/null) $(wildcard $(QAIC_DIR)/src/Linux_ReleaseG/ship/qaic))
qaic-check:
	@if [ -n "$(QAIC)" ] && "$(QAIC)" -v >/dev/null 2>&1; then \
	  echo "qaic: $(QAIC)"; "$(QAIC)" -v | head -1; \
	else \
	  echo "qaic not found (looked on PATH and in $(QAIC_DIR)/src/Linux_ReleaseG/ship)."; \
	  echo "The SDK's qaic is x86-64 only. Build it from source, in this order:"; \
	  echo ""; \
	  echo "  sudo apt-get install make git"; \
	  echo "  git clone https://github.com/qualcomm/QAIC.git $(QAIC_DIR)"; \
	  echo "  curl --proto '=https' --tlsv1.2 -sSf https://get-ghcup.haskell.org | sh   # if ~/.ghcup is missing"; \
	  echo "  source ~/.ghcup/env"; \
	  echo "  ghcup install ghc 9.10.3"; \
	  echo "  ghcup set ghc 9.10.3"; \
	  echo "  ghcup install cabal 3.12.1.0"; \
	  echo "  ghcup set cabal 3.12.1.0"; \
	  echo "  cd $(QAIC_DIR)/src && cabal update && make"; \
	  echo ""; \
	  echo "The binary lands in $(QAIC_DIR)/src/Linux_ReleaseG/ship/qaic"; \
	  echo "(not dist-newstyle as QAIC's README says). Or pass QAIC=/path/to/qaic."; \
	  exit 1; \
	fi

# Challenges (CHALLENGES.md, challenges/).  make grade-01 grades
# challenges/01-*/solution.c; SOL=path grades another file.  The scorecard
# lands in the challenge's directory.
grade-%: 00-hello.so
	@CC="$(CC)" LPATH="$(LPATH)" UDMA="$(UDMA)" python3 challenges/grade.py $* $(if $(SOL),--solution $(SOL))

# Maintainers only: record the grader checksums after changing a grader.
grader-sums:
	cd $(PWD) && sha256sum challenges/hx.h challenges/harness.h challenges/grade.py \
	    challenges/*/grade.c challenges/*/checks.json hexkit.h > challenges/SHA256SUMS

# HTML versions of the Markdown docs. The .md files are the source of truth:
# edit those, never the .html (make clean deletes every .html that has a .md
# beside it). CLAUDE.md is only an include of AGENTS.md; docs/ holds the manual.
MD   = $(shell find . -path ./docs -prune -o -name '*.md' ! -name CLAUDE.md -print)
HTML = $(MD:.md=.html)
html: $(HTML)
%.html: %.md tools/md2html.py
	python3 tools/md2html.py $< $@

clean:
	rm -rf $(LESSONS:%=%.so) $(LESSONS:%=%-arm) lesson-template.so output.txt check-logs \
	    grade-*.so grade.json
	rm -f $(HTML)

# One-time setup: link the SDK's runner and its DSP-side skeleton here.
links:
	ln -sf $(SDK)/libs/run_main_on_hexagon/ship/UbuntuARM_aarch64/run_main_on_hexagon
	ln -sf $(SDK)/libs/run_main_on_hexagon/ship/hexagon_toolv19_v75/librun_main_on_hexagon_skel.so

claude:
	claude --resume ###
