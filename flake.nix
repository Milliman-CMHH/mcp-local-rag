{
  description = "A fully local MCP server for RAG over PDFs, DOCX, and plaintext files";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
    flake-parts.url = "github:hercules-ci/flake-parts";
    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    inputs@{
      flake-parts,
      nixpkgs,
      uv2nix,
      pyproject-nix,
      pyproject-build-systems,
      ...
    }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      systems = [
        "aarch64-darwin"
        "aarch64-linux"
        "x86_64-darwin"
        "x86_64-linux"
      ];

      perSystem =
        {
          pkgs,
          lib,
          ...
        }:
        let
          # Load the uv workspace from the current directory
          workspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ./.; };

          # Create package overlay from workspace
          overlay = workspace.mkPyprojectOverlay {
            sourcePreference = "wheel";
          };

          # Construct the Python package set
          python = pkgs.python313;

          pythonSet =
            (pkgs.callPackage pyproject-nix.build.packages {
              inherit python;
            }).overrideScope
              (
                lib.composeManyExtensions [
                  pyproject-build-systems.overlays.default
                  overlay
                ]
              );

          # The virtual environment with all dependencies
          venv = pythonSet.mkVirtualEnv "mcp-local-rag-env" workspace.deps.default;

          # Wrapped package that includes system dependencies in PATH
          mcp-local-rag = pkgs.symlinkJoin {
            name = "mcp-local-rag";
            paths = [ venv ];
            buildInputs = [ pkgs.makeWrapper ];
            postBuild = ''
              # Wrap the main executable to include runtime deps in PATH
              wrapProgram $out/bin/mcp-local-rag \
                --prefix LD_LIBRARY_PATH : ${
                  lib.makeLibraryPath [
                    pkgs.stdenv.cc.cc.lib
                    pkgs.zlib
                  ]
                }
            '';
          };

        in
        {
          # Export the wrapped package
          packages = {
            default = mcp-local-rag;
            inherit mcp-local-rag venv;
          };

          # Development shell
          devShells.default = pkgs.mkShell {
            packages = with pkgs; [
              git
              go
              nixfmt
              nodejs_24
              uv
            ];

            env = {
              UV_NO_MANAGED_PYTHON = 1;
              UV_PYTHON_DOWNLOADS = "never";
              # Required for numpy/torch native libraries on NixOS
              LD_LIBRARY_PATH = lib.makeLibraryPath [
                pkgs.stdenv.cc.cc.lib
                pkgs.zlib
              ];
            };

            nativeBuildInputs = with pkgs; [
              python313
            ];

            # tools/prek's lockfile pins prek; npm reinstalls it when the lockfile changes.
            shellHook = ''
              prek_dir="$(git rev-parse --show-toplevel)/tools/prek"
              if [ ! -x "$prek_dir/node_modules/.bin/prek" ] || [ "$prek_dir/package-lock.json" -nt "$prek_dir/node_modules/.package-lock.json" ]; then
                npm ci --prefix "$prek_dir" --ignore-scripts --no-audit --no-fund --silent
              fi
              "$prek_dir/node_modules/.bin/prek" install --quiet
            '';
          };
        };
    };
}
