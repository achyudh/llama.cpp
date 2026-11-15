# Development environment for the Radeon RX 9070 XT (gfx1201, RDNA 4) on the ROCm release pinned by
# flake.lock: a runtime wrapper that exposes only that GPU, a CMake configure helper and the shell.
#
#   nix develop .#rocm-rx9070xt        # then: llama-rocm-configure build-rocm && cmake --build build-rocm
{
  perSystem =
    {
      config,
      lib,
      pkgs,
      pkgsRocm,
      system,
      ...
    }:
    let
      supported = system == "x86_64-linux";
      rocm = pkgsRocm.rocmPackages;

      gpuTarget = "gfx1201";
      # KFD topology encoding of gfx1201 (major * 10000 + minor * 100 + stepping).
      gfxTargetVersion = "120001";

      # The Ryzen iGPU (gfx1036) is a second KFD agent with no kernels in this build. Expose only the
      # gfx1201 device so ROCm0 is always the RX 9070 XT. An explicit ROCR_VISIBLE_DEVICES wins.
      rocm-env = pkgs.writeShellApplication {
        name = "llama-rocm-env";
        runtimeInputs = [
          pkgs.gawk
          pkgs.bc
        ];
        text = ''
          target="''${LLAMA_ROCM_GFX_TARGET_VERSION:-${gfxTargetVersion}}"

          # ROCr matches "GPU-" plus the 16-digit upper-case hex KFD unique_id.
          find_devices() {
            local topology=/sys/class/kfd/kfd/topology/nodes node=0 props version id hex list=""
            while [ -r "$topology/$node/properties" ]; do
              props="$topology/$node/properties"
              version=$(awk '$1 == "gfx_target_version" { print $2 }' "$props")
              id=$(awk '$1 == "unique_id" { print $2 }' "$props")
              if [ "$version" = "$target" ] && [ -n "$id" ] && [ "$id" != 0 ]; then
                hex=$(echo "obase=16; $id" | bc)
                while [ "''${#hex}" -lt 16 ]; do hex="0$hex"; done
                list="''${list:+$list,}GPU-$hex"
              fi
              node=$((node + 1))
            done
            printf '%s' "$list"
          }

          # An empty filter hides every GPU; fail instead of silently running without one.
          if [ -n "''${ROCR_VISIBLE_DEVICES+x}" ]; then
            devices="$ROCR_VISIBLE_DEVICES"
            if [ -z "$devices" ]; then
              echo "llama-rocm-env: ROCR_VISIBLE_DEVICES is set but empty, which hides every GPU" >&2
              exit 1
            fi
          else
            devices=$(find_devices)
            if [ -z "$devices" ]; then
              echo "llama-rocm-env: no GPU with gfx_target_version $target in KFD topology; set ROCR_VISIBLE_DEVICES" >&2
              exit 1
            fi
          fi

          if [ "''${1:-}" = "--print" ]; then
            printf '%s\n' "$devices"
            exit 0
          fi
          if [ "$#" -eq 0 ]; then
            echo "usage: llama-rocm-env --print | llama-rocm-env <command> [args...]" >&2
            exit 2
          fi
          export ROCR_VISIBLE_DEVICES="$devices"
          exec "$@"
        '';
      };

      # Configure a local CMake build for this machine: HIP for gfx1201, the host's instruction sets, tests.
      rocm-configure = pkgs.writeShellApplication {
        name = "llama-rocm-configure";
        text = ''
          if [ ! -f include/llama.h ] || [ ! -f CMakeLists.txt ]; then
            echo "llama-rocm-configure: run from the llama.cpp source root" >&2
            exit 1
          fi
          build_dir="''${1:-build-rocm}"
          [ "$#" -gt 0 ] && shift

          # CMake deletes the whole cache (and with it -D options such as GGML_HIP) when an existing build
          # directory sees a different compiler path, even a symlink to the same compiler. Pass the HIP
          # compiler only to fresh directories, and refuse a real mismatch instead of silently resetting.
          hip_compiler=${rocm.llvm.clang}/bin/clang
          compiler_args=()
          cache="$build_dir/CMakeCache.txt"
          cached=""
          [ -f "$cache" ] && cached=$(sed -n 's/^CMAKE_HIP_COMPILER:[A-Z]*=//p' "$cache" | head -n 1)
          if [ -z "$cached" ]; then
            compiler_args=(-DCMAKE_HIP_COMPILER="$hip_compiler")
          elif [ "$(readlink -f "$cached")" != "$(readlink -f "$hip_compiler")" ]; then
            echo "llama-rocm-configure: $build_dir uses HIP compiler $cached, not $hip_compiler." >&2
            echo "Reconfiguring would make CMake reset the cache. Use a new build directory, or remove" >&2
            echo "$cache and $build_dir/CMakeFiles first." >&2
            exit 1
          fi

          # GGML_NATIVE is explicit: the shell sets SOURCE_DATE_EPOCH, which turns ggml's default off.
          # No ccache: after a ggml-cuda header change it served objects compiled against the old header for
          # most HIP translation units, linking two layouts of ggml_backend_cuda_context into libggml-hip.
          exec cmake -S . -B "$build_dir" -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DGGML_HIP=ON \
            -DGGML_CCACHE=OFF \
            "''${compiler_args[@]}" \
            -DGPU_TARGETS=${gpuTarget} \
            -DAMDGPU_TARGETS=${gpuTarget} \
            -DCMAKE_HIP_ARCHITECTURES=${gpuTarget} \
            -DGGML_NATIVE=ON \
            -DLLAMA_BUILD_TESTS=ON \
            "$@"
        '';
      };
    in
    {
      devShells = lib.optionalAttrs supported {
        rocm-rx9070xt = pkgs.mkShell {
          name = "rocm-rx9070xt";
          inputsFrom = [ config.legacyPackages.llamaPackagesRocm.llama-cpp ];
          packages = [
            rocm.rocminfo
            rocm.rocm-smi
            rocm.amdsmi
            rocm.rocprofiler-sdk
            rocm.rocm-bandwidth-test
            (pkgs.python3.withPackages (p: [
              p.numpy
              p.matplotlib
            ]))
            rocm-env
            rocm-configure
          ];
          # mkShell does not inherit the package's env attribute through inputsFrom.
          env = {
            ROCM_PATH = "${rocm.clr}";
            HIP_DEVICE_LIB_PATH = "${rocm.rocm-device-libs}/amdgcn/bitcode";
            # The cc-wrapper drops -march=native unless this is 0, and ggml then builds the CPU backend for
            # baseline x86-64 without a warning. A local build is for this machine only.
            NIX_ENFORCE_NO_NATIVE = "0";
          };
          shellHook = ''
            if [ -z "''${ROCR_VISIBLE_DEVICES+x}" ] && devices=$(llama-rocm-env --print 2>/dev/null); then
              export ROCR_VISIBLE_DEVICES="$devices"
            fi
            echo "Entering rocm-rx9070xt devShell (ROCR_VISIBLE_DEVICES=''${ROCR_VISIBLE_DEVICES:-unset})"
            echo "  llama-rocm-configure [build-dir]   configure a local build for this machine"
          '';
        };
      };
    };
}
