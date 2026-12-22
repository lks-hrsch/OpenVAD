{
  description = "OpenVAD: training, inference engine and thesis";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    git-hooks = {
      url = "github:cachix/git-hooks.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # The docs shell builds tudcd-scr from this input, not from the docs/tudcd-scr submodule: self.submodules
    # would make every Nix user fetch the tools/ submodules too. The rev here and the gitlink of
    # docs/tudcd-scr must name the same commit; change both together (see docs/README.md).
    tudcd-scr = {
      url = "github:tud-cd/tudcd-scr/c436bf5dfd1b178316baa2e712b7cbad857dc086";
      flake = false;
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
      git-hooks,
      tudcd-scr,
    }:
    let
      systems = [
        "aarch64-darwin"
        "x86_64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f system);
      pkgsFor =
        system:
        import nixpkgs {
          inherit system;
          overlays = [ rust-overlay.overlays.default ];
        };

      # One attrset so other shells can reuse it (mkShell inputsFrom drops env vars).
      shellEnv =
        pkgs:
        {
          UV_PYTHON = "${pkgs.python312}/bin/python3";
          UV_PYTHON_DOWNLOADS = "never";
          UV_PROJECT_ENVIRONMENT = ".venv";
        }
        // pkgs.lib.optionalAttrs pkgs.stdenv.isLinux {
          LD_LIBRARY_PATH =
            pkgs.lib.makeLibraryPath [
              pkgs.stdenv.cc.cc.lib
              pkgs.zlib
              # libc++.so.1 and libc++abi.so.1 for the TEN VAD benchmark adapter.
              pkgs.llvmPackages.libcxx
            ]
            + ":/run/opengl-driver/lib";
        };

      # The one ffmpeg of every shell: nixpkgs' ffmpeg 8.1.3 with only what the dataset builder, its tests and
      # `just fetch ava` use. Everything native (the MP3, Vorbis, FLAC, Opus, AAC and PCM decoders, g722, the
      # Ogg, Matroska and WAV demuxers, the resampler) is built in whatever the flags. The libraries are the Opus,
      # AMR-NB and AMR-WB encoders of the stored codec legs (the AMR ones need version3, so GPL stays off), libvorbis
      # (the codec tests encode Ogg Vorbis with it) and TLS for the AVA S3 mirror. ffmpeg-full loads 291 shared
      # libraries on every spawn (about 80 ms) and the builder spawns ffmpeg per clip. The same flags, as configure
      # flags, are in data/README.md for a machine without Nix.
      ffmpegFor =
        pkgs:
        pkgs.ffmpeg_8.override {
          withFullDeps = false;
          withSmallDeps = false;
          withHeadlessDeps = false;
          withGPL = false;
          withVersion3 = true;
          withOpus = true;
          withVorbis = true;
          withOpencoreAmrnb = true;
          withVoAmrwbenc = true;
          withGnutls = true;
          withZlib = true;
          withNetwork = true;
          # Off, ffmpeg 8.1.3 fails to compile libavutil/tests/pixelutils.c.
          withPixelutils = true;
          # Both on in ffmpeg-full. Hardcoded tables replace tables generated at run time with a libm that may round differently.
          withHardcodedTables = true;
          withSafeBitstreamReader = true;
          buildFfmpeg = true;
          buildFfprobe = true;
          buildAvcodec = true;
          # Off, tools/uncoded_frame fails to link.
          buildAvdevice = true;
          buildAvformat = true;
          buildAvfilter = true;
          buildAvutil = true;
          buildSwresample = true;
          buildSwscale = true;
        };

      # TeX Live set for the thesis; extend only when LuaLaTeX reports "file not found".
      texFor =
        pkgs:
        pkgs.texliveBasic.withPackages (
          ps: with ps; [
            koma-script
            fontspec
            luaotfload
            babel-english
            biblatex
            biber
            acro
            siunitx
            pdfpages
            pgf
            l3build
            latexmk
            chktex
            latexindent
            # biblatex warns without csquotes when babel is loaded.
            csquotes
            # Required by tudcd-scr and the packages it loads.
            fontaxes
            newtx
            noto
            notomath
            pdflscape
            qrcode
            ragged2e
            translations
            txfonts
            xkeyval
            xurl
          ]
        );

      # tudcd-scr ships only .dtx sources; unpack them into a TEXMFHOME tree.
      tudcdFor =
        pkgs:
        pkgs.stdenvNoCC.mkDerivation {
          pname = "tudcd-scr";
          version = "0.7.1";
          src = tudcd-scr;
          nativeBuildInputs = [ (pkgs.texliveBasic.withPackages (ps: [ ps.l3build ])) ];
          buildPhase = "HOME=$TMPDIR l3build unpack";
          installPhase = ''
            mkdir -p $out/tex/latex/tudcd-scr
            cp build/unpacked/*.cls build/unpacked/*.sty $out/tex/latex/tudcd-scr/
            cp -r source/logo $out/tex/latex/tudcd-scr/
          '';
        };

      # withUvLock is off for checks: the Nix sandbox has no network.
      hooksFor =
        system: withUvLock:
        let
          pkgs = pkgsFor system;
          rust = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
        in
        git-hooks.lib.${system}.run {
          src = ./.;
          # Third-party submodule (pinned upstream), must not be reformatted.
          excludes = [ "^docs/tudcd-scr/" ];
          # The stock pre-commit test deps (dotnet, swift) have no darwin cache and build from source.
          package = pkgs.pre-commit.overridePythonAttrs {
            doCheck = false;
            dontUsePytestCheck = true;
            nativeCheckInputs = [ ];
            preCheck = "";
          };
          hooks = {
            ruff.enable = true;
            ruff-format.enable = true;
            rustfmt = {
              enable = true;
              packageOverrides = {
                cargo = rust;
                rustfmt = rust;
              };
            };
            nixfmt.enable = true;
            end-of-file-fixer.enable = true;
            trim-trailing-whitespace.enable = true;
            check-added-large-files = {
              enable = true;
              args = [ "--maxkb=500" ];
            };
            # Notebook outputs hold dataset audio, which must not reach Git (ADR 0024).
            notebook-outputs = {
              enable = true;
              name = "notebook-outputs";
              entry = "${pkgs.python312}/bin/python training/src/openvad_train/notebook_outputs.py";
              files = "\\.ipynb$";
            };
          }
          // pkgs.lib.optionalAttrs withUvLock {
            uv-lock = {
              enable = true;
              name = "uv-lock";
              entry = "${pkgs.uv}/bin/uv lock --check --offline";
              files = "^(pyproject\\.toml|uv\\.lock|(training|inferencing/[^/]+|benchmarking/(bench|driver))/pyproject\\.toml)$";
              pass_filenames = false;
            };
          };
        };
    in
    {
      formatter = forAllSystems (system: (pkgsFor system).nixfmt);

      checks = forAllSystems (system: {
        pre-commit = hooksFor system false;
      });

      devShells = forAllSystems (
        system:
        let
          pkgs = pkgsFor system;
          rust = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
          default = pkgs.mkShell (
            shellEnv pkgs
            // {
              packages = [
                rust
                pkgs.maturin
                pkgs.uv
                (ffmpegFor pkgs)
                pkgs.python312
                pkgs.just
                pkgs.nixfmt
              ]
              # Praat is the owner's hand-check labelling tool (ADR 0025), runs as a tool, never enters the release (Linux only in nixpkgs).
              ++ pkgs.lib.optionals pkgs.stdenv.isLinux [ pkgs.praat ];
              inherit (hooksFor system true) shellHook;
            }
          );
        in
        {
          inherit default;
          # Tools for `just build-mfa` (tools/README.md): enter with `nix develop .#align`.
          align = pkgs.mkShell (
            shellEnv pkgs
            // {
              inputsFrom = [ default ];
              packages = [
                pkgs.cmake
                pkgs.curl
                pkgs.sqlite
                (pkgs.postgresql.withPackages (ps: [ ps.pgvector ]))
              ];
            }
            // pkgs.lib.optionalAttrs pkgs.stdenv.isLinux {
              OPENBLAS_ROOT = pkgs.symlinkJoin {
                name = "openblas-root";
                paths = [
                  # Not pkgs.openblas: on x86_64 that is ILP64 (64-bit integers) and Kaldi passes 32-bit ones.
                  pkgs.openblasCompat
                  pkgs.openblasCompat.dev
                  # Kaldi links -lgfortran with OpenBLAS.
                  pkgs.gfortran.cc.lib
                ];
              };
            }
          );
          docs = pkgs.mkShell (
            shellEnv pkgs
            // {
              inputsFrom = [ default ];
              packages = [ (texFor pkgs) ];
              TEXMFHOME = tudcdFor pkgs;
            }
          );
        }
      );
    };
}
