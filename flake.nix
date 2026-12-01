{
  description = "DiffMath handwriting training with Burn and CubeCL on ROCm";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/6510408d147d8c5e6d76043e899e9251756f6a75";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      inherit (pkgs) lib;
      rocm = pkgs.rocmPackages;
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
          --set-rpath "${lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ]}" "$prefix/bin/llvm-config"
        touch "$prefix/.tracel-llvm-installed"
      '';
      bitcode = "${rocm.rocm-device-libs}/amdgcn/bitcode";
      hipLibraries = lib.makeLibraryPath [ rocm.clr rocm.rocm-runtime ];
      environment = {
        XDG_DATA_HOME = llvmData;
        CUBECL_ROCM_DEVICE_LIB_PATH = bitcode;
        AMDGPU_ASIC_ID_TABLE_PATHS = "${pkgs.libdrm}/share/libdrm";
        RUSTFLAGS = "-C link-arg=-fuse-ld=lld";
      };
      dependencies = [ pkgs.sqlite pkgs.zlib ];
      tools = [ pkgs.pkg-config pkgs.llvmPackages.lld ];
      toolchain = pkgs.mkShell (environment // {
        nativeBuildInputs = [ pkgs.cargo pkgs.rustc pkgs.rustfmt ] ++ tools;
        buildInputs = dependencies;
        shellHook = ''
          export LD_LIBRARY_PATH="${hipLibraries}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      });
      diffmath = pkgs.rustPlatform.buildRustPackage (environment // {
        pname = "diffmath";
        version = "0.1.0";
        src = lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [ ./Cargo.toml ./Cargo.lock ./src ];
        };
        cargoLock.lockFile = ./Cargo.lock;
        nativeBuildInputs = tools ++ [ pkgs.makeWrapper ];
        buildInputs = dependencies;
        doCheck = false;
        postFixup = ''
          wrapProgram "$out/bin/diffmath" \
            --prefix LD_LIBRARY_PATH : "${hipLibraries}" \
            --set-default CUBECL_ROCM_DEVICE_LIB_PATH "${bitcode}" \
            --suffix AMDGPU_ASIC_ID_TABLE_PATHS : "${environment.AMDGPU_ASIC_ID_TABLE_PATHS}"
        '';
        meta.mainProgram = "diffmath";
      });
      app = {
        type = "app";
        program = "${diffmath}/bin/diffmath";
        meta.description = "Run a DiffMath pipeline action with settings from diffmath.toml";
      };
    in {
      packages.${system} = { default = diffmath; pipeline = diffmath; rocm = diffmath; };
      apps.${system} = { default = app; pipeline = app; rocm = app; };
      devShells.${system} = { default = toolchain; inherit toolchain; };
    };
}
