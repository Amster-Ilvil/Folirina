# LaMa Manga runner notices

- `lama_manga_runner.py` implements the published LaMa FFCResNetGenerator inference architecture from [advimman/lama](https://github.com/advimman/lama), licensed under Apache-2.0. The accompanying license text is `LAMA-APACHE-2.0.txt`.
- The `lama-manga.safetensors` checkpoint is distributed separately and is declared MIT by the [mayocream/lama-manga model card](https://huggingface.co/mayocream/lama-manga).
- The runner loads the existing checkpoint at runtime; no weights or third-party model source are bundled into the source tree.
