{
  description = "DiffMath handwriting training and sampling";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/6510408d147d8c5e6d76043e899e9251756f6a75";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      hipPkgs = import nixpkgs {
        inherit system;
        config.rocmSupport = true;
      };
      hipTorch = hipPkgs.python313Packages.torch.override {
        gpuTargets = [ "gfx1201" ];
      };
      hipPython = hipPkgs.python313.withPackages (_: [ hipTorch ]);
      cpuPython = pkgs.python313.withPackages (ps: [ ps.torch ]);
      makeApp = python: pkgs.writeShellApplication {
        name = "diffmath";
        text = ''
          export PYTHONPATH=${self}
          exec ${python}/bin/python -m diffmath "$@"
        '';
      };
      tools = makeApp pkgs.python313;
      rocm = makeApp hipPython;
      cpu = makeApp cpuPython;
      app = package: { type = "app"; program = "${package}/bin/diffmath"; };
    in {
      packages.${system} = { default = tools; inherit rocm cpu; };
      apps.${system} = { default = app tools; rocm = app rocm; cpu = app cpu; };
      devShells.${system}.default = pkgs.mkShell {
        packages = [ pkgs.python313 ];
      };
      devShells.${system}.rocm = pkgs.mkShell {
        packages = [ hipPython ];
      };
    };
}
