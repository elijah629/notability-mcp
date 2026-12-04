{
  description = "DiffMath training and Scrawler inference with Burn and CubeCL";
  inputs.nixpkgs.url = "tarball+https://releases.nixos.org/nixos/unstable/nixos-27.05pre1132319.e713fda5ec9f/nixexprs.tar.zst";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      inherit (pkgs) lib;
      rocm = pkgs.rocmPackages;
      cppRuntime = pkgs.stdenv.cc.cc.lib;

      llvmVersion = "23.1.0-4";
      llvmBundle = pkgs.fetchurl {
        url = "https://github.com/tracel-ai/tracel-llvm/releases/download/v${llvmVersion}/linux-x64.tar.xz";
        hash = "sha256-w5S7GxCseF8W09ktaIqTQ7qGn3IOnPnKPxq/L0AfFl8=";
      };
      llvmData = pkgs.runCommand "diffmath-tracel-llvm-${llvmVersion}" {
        nativeBuildInputs = [ pkgs.patchelf pkgs.xz ];
      } ''
        mkdir -p "$out/tracel"
        tar -xf ${llvmBundle} -C "$out/tracel"
        prefix="$out/tracel/tracel-llvm-${llvmVersion}"
        patchelf --set-interpreter "${pkgs.stdenv.cc.libc}/lib/ld-linux-x86-64.so.2" \
          --set-rpath "${lib.makeLibraryPath [ cppRuntime ]}" "$prefix/bin/llvm-config"
        touch "$prefix/.tracel-llvm-installed"
      '';

      buildTools = [ pkgs.pkg-config pkgs.llvmPackages.lld ];
      buildLibraries = [ pkgs.sqlite ];
      buildEnvironment = {
        XDG_DATA_HOME = llvmData;
        RUSTFLAGS = "-C target-cpu=znver4 -C link-arg=-fuse-ld=lld";
      };
      runtimeLibraries = lib.makeLibraryPath (buildLibraries ++ [ cppRuntime rocm.clr rocm.rocm-runtime ]);
      runtimeEnvironment = {
        CUBECL_ROCM_DEVICE_LIB_PATH = "${rocm.rocm-device-libs}/amdgcn/bitcode";
        AMDGPU_ASIC_ID_TABLE_PATHS = "${pkgs.libdrm}/share/libdrm";
      };

      toolchain = pkgs.mkShell (buildEnvironment // runtimeEnvironment // {
        nativeBuildInputs = buildTools ++ [ pkgs.cargo pkgs.rustc pkgs.rustfmt pkgs.python3 ];
        buildInputs = buildLibraries;
        shellHook = ''
          export LD_LIBRARY_PATH="${runtimeLibraries}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      });
      sources = name: lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions ([
          ./Cargo.toml ./Cargo.lock
          ./diffmath/Cargo.toml ./diffmath/src
          ./scrawler/Cargo.toml ./scrawler/src
        ] ++ lib.optionals (name == "diffmath") [ ./diffmath/vocab.json ./diffmath/diffmath.toml ]);
      };
      build = name: { extraFlags ? [ ], gpu ? false }: pkgs.rustPlatform.buildRustPackage (
        (if gpu then buildEnvironment else { }) // {
          pname = name;
          version = "0.1.0";
          src = sources name;
          cargoLock.lockFile = ./Cargo.lock;
          cargoBuildFlags = [ "-p" name ] ++ extraFlags;
          nativeBuildInputs = buildTools;
          buildInputs = lib.optionals gpu buildLibraries;
          doCheck = false;
          meta.mainProgram = name;
        }
      );
      wrapRocm = binary: pkgs.runCommand "${binary.pname}-rocm-${binary.version}" {
        nativeBuildInputs = [ pkgs.makeWrapper ];
        meta.mainProgram = binary.pname;
      } ''
        makeWrapper "${binary}/bin/${binary.pname}" "$out/bin/${binary.pname}" \
          --prefix LD_LIBRARY_PATH : "${runtimeLibraries}" \
          --set-default CUBECL_ROCM_DEVICE_LIB_PATH "${runtimeEnvironment.CUBECL_ROCM_DEVICE_LIB_PATH}" \
          --suffix AMDGPU_ASIC_ID_TABLE_PATHS : "${runtimeEnvironment.AMDGPU_ASIC_ID_TABLE_PATHS}"
        env -u LD_LIBRARY_PATH "$out/bin/${binary.pname}" --help >/dev/null
      '';
      diffmath = wrapRocm (build "diffmath" { gpu = true; });
      scrawler = build "scrawler" { };
      scrawlerRocm = wrapRocm (build "scrawler" {
        gpu = true;
        extraFlags = [ "--no-default-features" "--features" "rocm" ];
      });
      app = name: package: description: {
        type = "app";
        program = "${package}/bin/${name}";
        meta.description = description;
      };
      pipelineApp = app "diffmath" diffmath "Run a DiffMath pipeline action with settings from diffmath.toml";
    in {
      packages.${system} = {
        default = diffmath;
        pipeline = diffmath;
        rocm = diffmath;
        inherit scrawler;
        scrawler-rocm = scrawlerRocm;
      };
      apps.${system} = {
        default = pipelineApp;
        pipeline = pipelineApp;
        rocm = pipelineApp;
        scrawler = app "scrawler" scrawler "Generate English pen strokes with Scrawler on CPU";
        scrawler-rocm = app "scrawler" scrawlerRocm "Generate English pen strokes with Scrawler on ROCm";
      };
      devShells.${system} = { default = toolchain; inherit toolchain; };
    };
}
