{
  description = "Notability MCP, document workflows, and portable handwriting models";
  inputs.nixpkgs.url = "tarball+https://releases.nixos.org/nixos/unstable/nixos-27.05pre1132319.e713fda5ec9f/nixexprs.tar.zst";

  outputs = { nixpkgs, ... }:
    let
      systems = [ "x86_64-linux" "aarch64-darwin" ];
      eachSystem = nixpkgs.lib.genAttrs systems;
      perSystem = system:
      let
      pkgs = import nixpkgs { inherit system; };
      inherit (pkgs) lib;
      linux = pkgs.stdenv.isLinux;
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

      documents = [ pkgs.ffmpeg pkgs.poppler-utils ];
      shell = training: pkgs.mkShell ((lib.optionalAttrs training (buildEnvironment // runtimeEnvironment)) // {
        nativeBuildInputs = buildTools ++ [ pkgs.cargo pkgs.rustc pkgs.rustfmt pkgs.python3 ] ++ documents;
        buildInputs = buildLibraries;
        shellHook = lib.optionalString training ''
          export LD_LIBRARY_PATH="${runtimeLibraries}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      });
      sources = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          ./Cargo.toml ./Cargo.lock ./crates ./docs/examples/diffmath.toml
        ];
      };
      build = name: { package ? name, extraFlags ? [ ], gpu ? false, tools ? [ ] }: pkgs.rustPlatform.buildRustPackage (
        (lib.optionalAttrs (gpu && linux) buildEnvironment) // {
          pname = name;
          version = "0.1.0";
          src = sources;
          cargoLock.lockFile = ./Cargo.lock;
          cargoBuildFlags = [ "-p" package "--bin" name ] ++ extraFlags;
          nativeBuildInputs = buildTools ++ lib.optional (tools != [ ]) pkgs.makeWrapper;
          buildInputs = buildLibraries;
          CARGO_INCREMENTAL = "0";
          doCheck = false;
          installPhase = ''
            runHook preInstall
            binary="target/${pkgs.stdenv.hostPlatform.rust.rustcTarget}/release/${name}"
            install -Dm755 "$binary" "$out/bin/${name}"
            ${lib.optionalString (tools != [ ]) ''
              wrapProgram "$out/bin/${name}" --prefix PATH : "${lib.makeBinPath tools}"
            ''}
            runHook postInstall
          '';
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
      acceleratorFlags = feature: [ "--no-default-features" "--features" feature ];
      nativeInference = lib.optionalAttrs (!linux) { extraFlags = acceleratorFlags "metal"; };
      notability-train = wrapRocm (build "notability-train" {
        package = "notability-diffmath";
        gpu = true;
        extraFlags = acceleratorFlags "training,persistent-cache";
      });
      packages = {
        default = notability-mcp;
        notability-mcp = build "notability-mcp" ({ tools = documents; } // nativeInference);
        notability-ingest = build "notability-ingest" { tools = documents; };
        notability-note = build "notability-note" { tools = documents; };
      } // lib.optionalAttrs linux {
        inherit notability-train;
        pipeline = notability-train;
        notability-mcp-rocm = wrapRocm (build "notability-mcp" {
          gpu = true;
          tools = documents;
          extraFlags = acceleratorFlags "rocm";
        });
      };
      notability-mcp = packages.notability-mcp;
      programName = name:
        if name == "pipeline" then "notability-train"
        else if builtins.elem name [ "default" "notability-mcp-rocm" ] then "notability-mcp"
        else name;
      in {
        inherit packages;
        apps = lib.mapAttrs (name: package: {
          type = "app";
          program = "${package}/bin/${programName name}";
        }) packages;
        devShells = { default = shell false; } // lib.optionalAttrs linux { training = shell true; };
      };
    in {
      packages = eachSystem (system: (perSystem system).packages);
      apps = eachSystem (system: (perSystem system).apps);
      devShells = eachSystem (system: (perSystem system).devShells);
    };
}
