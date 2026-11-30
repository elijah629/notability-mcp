{
  description = "DiffMath handwriting training in Rust with ROCm";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/6510408d147d8c5e6d76043e899e9251756f6a75";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      inherit (pkgs) lib;
      libtorch = import ./nix/libtorch-rocm.nix { inherit pkgs; };
      environment = {
        LIBTORCH = "${libtorch}/torch";
        LIBTORCH_CXX11_ABI = "1";
        LD_LIBRARY_PATH = "${libtorch}/torch/lib";
        AMDGPU_ASIC_ID_TABLE_PATHS = "${pkgs.libdrm}/share/libdrm";
      };
      dependencies = [ pkgs.sqlite pkgs.zlib ];
      toolchain = {
        nativeBuildInputs = [ pkgs.cargo pkgs.rustc pkgs.rustfmt pkgs.pkg-config ];
        buildInputs = dependencies;
      };
      diffmath = pkgs.rustPlatform.buildRustPackage (environment // {
        pname = "diffmath";
        version = "0.1.0";
        src = lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [ ./Cargo.toml ./Cargo.lock ./build.rs ./src ];
        };
        cargoLock.lockFile = ./Cargo.lock;
        nativeBuildInputs = [ pkgs.pkg-config pkgs.makeWrapper ];
        buildInputs = dependencies;
        doCheck = false;
        postFixup = ''
          wrapProgram "$out/bin/diffmath" \
            --prefix LD_LIBRARY_PATH : "${environment.LD_LIBRARY_PATH}" \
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
      devShells.${system} = {
        default = pkgs.mkShell (toolchain // environment);
        toolchain = pkgs.mkShell toolchain;
      };
    };
}
