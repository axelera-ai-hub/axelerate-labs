"""DINOv3 ViT-S/16 and ViT-B/16 image features, int8 on Metis.

One RGB image in, DINOv3's features out: the CLS embedding, the 4 register tokens and one feature
vector per 16x16 patch. The whole network runs on Metis in one dispatch: the patch embedding, the
12 transformer blocks with rotary position embeddings, and the final LayerNorm. The host resizes the
image to a square, maps every pixel to int8 with one table lookup per channel and cuts the image
into patches; afterwards it only splits the device output into its tokens.

    FeatureModel         the compiled model plus its host stages: resize -> int8 -> Metis -> tokens
    FeatureModel.embed   one RGB image -> {"cls", "cls_l2norm", "registers", "patch_tokens"}
    load_model           pick a build by variant (small / base), input size (224 / 512) and cores

NumPy and Pillow only. See IMPLEMENTATION.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
VARIANTS = {"small": "ViT-S/16", "base": "ViT-B/16"}
SIZES = (224, 512)
DEFAULT_VARIANT, DEFAULT_SIZE = "base", 512
# The fastest build of each variant and size (AIPU cores it is sharded over). ViT-S/16 at 224 is
# faster on 3 cores than on 4: at 201 tokens a fourth core's share no longer pays for the extra
# synchronisation. Every variant and size also has a 1-core build (cores=1).
DEFAULT_CORES = {("small", 224): 3, ("small", 512): 4, ("base", 224): 4, ("base", 512): 4}

PIXEL_MEAN = (0.485, 0.456, 0.406)  # RGB mean/std normalization the checkpoint was trained with
PIXEL_STD = (0.229, 0.224, 0.225)
PATCH = 16
N_PREFIX = 5  # token 0 = CLS, tokens 1..4 = registers

_NP_DTYPE = {"int8": np.int8, "int16": np.int16, "int32": np.int32, "float16": np.float16, "float32": np.float32}


def artifact_name(variant: str, size: int, cores: int) -> str:
    return f"dinov3_{variant}_{size}_c{cores}"


class FeatureModel:
    """DINOv3 on Metis: host resize + int8 lookup + patch cut, the whole network in one dispatch."""

    def __init__(self, artifact_dir) -> None:
        artifact_dir = Path(artifact_dir)
        model_json = artifact_dir / "model.json"
        if not model_json.exists():
            raise FileNotFoundError(f"{model_json} not found: run scripts/fetch_artifacts.sh")
        meta = json.loads((artifact_dir / "meta.json").read_text())
        self.name = f"DINOv3 {meta['backbone']}"  # e.g. "DINOv3 ViT-B/16"
        self.size = int(meta["image_size"])
        self.grid = self.size // PATCH
        self.cores = int(meta["cores"])
        self.sub_devices = int(meta["sub_devices"])
        self.seq_real, self.seq_pad = int(meta["seq_real"]), int(meta["seq_pad"])

        # Mean/std normalization, the int8 input scale, rounding and clamping folded into one
        # 256-entry lookup table per channel: uint8 pixel -> int8 device input.
        u = np.arange(256, dtype=np.float32) / np.float32(255.0)
        scale = np.float32(meta["pixel_scale"])
        self._lut = np.stack([np.clip(np.round(((u - np.float32(PIXEL_MEAN[c])) / np.float32(PIXEL_STD[c])) / scale),
                                      -127, 127) for c in range(3)]).astype(np.int8)

        spec = json.loads(model_json.read_text())["graphs"]["encode"]
        self._input_order = [i["name"] for i in spec["inputs"]]
        self._inputs = {i["name"]: np.zeros(tuple(i["shape"]), _NP_DTYPE[i["dtype"]]) for i in spec["inputs"]}
        (out,) = spec["outputs"]
        self._out = np.zeros(tuple(out["shape"]), _NP_DTYPE[out["dtype"]])
        # The rotary-embedding table and the attention mask of the padded keys are constant per
        # input size; they ship with the build.
        consts = np.load(artifact_dir / "consts.npz")
        for name in self._input_order:
            if name != "pixels":
                self._inputs[name][...] = consts[name]

        from axelera.runtime import Context

        self.ctx = Context()
        try:
            devices = self.ctx.list_devices()
            if not devices:
                raise RuntimeError("no Metis device found (is the metis driver loaded?)")
            # A build whose shared L2 buffers exceed one core's share reserves more sub-devices than
            # it has cores (the 1-core ViT-B/16 512 build reserves 2); meta.json carries the count.
            self.connection = self.ctx.device_connect(device=devices[0], num_sub_devices=self.sub_devices)
            self._model = self.ctx.load_model(str(model_json))
            self.instance = self.connection.load_model_instance(self._model)
        except BaseException:
            self.release()
            raise

    # -- stages ----------------------------------------------------------------------------------

    def preprocess(self, image_rgb: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 RGB -> the (size, size, 3) image the model sees: the whole image resized
        to a square with antialiased bicubic interpolation (no crop; other aspect ratios are stretched)."""
        img = Image.fromarray(np.ascontiguousarray(image_rgb)).resize((self.size, self.size), Image.BICUBIC)
        return np.asarray(img, dtype=np.uint8)

    def quantize(self, img: np.ndarray) -> None:
        """(size, size, 3) uint8 -> the device input: int8 through the lookup tables, cut into 16x16
        patches. The patch embedding runs on Metis as a matmul, so each patch is flattened in
        (channel, row, column) order (768 values = 12 words of 64)."""
        q = np.empty(img.shape, np.int8)
        for c in range(3):
            q[..., c] = self._lut[c][img[..., c]]
        g, p = self.grid, PATCH
        cols = q.transpose(2, 0, 1).reshape(3, g, p, g, p).transpose(1, 3, 0, 2, 4).reshape(g * g, 3 * p * p)
        pixels = self._inputs["pixels"].reshape(g * g, -1)
        pixels[:, : cols.shape[1]] = cols

    def dispatch(self) -> None:
        """One device call: the whole network, int8 pixels to the LayerNormed fp16 tokens."""
        inputs = [self._inputs[n] for n in self._input_order]
        self.instance._run_graph(graph="encode", inputs=inputs, outputs=[self._out])

    def postprocess(self) -> dict:
        """Device output -> float32 tokens: CLS, the 4 registers and the (grid, grid, D) patch features.
        The device pads the sequence to a multiple of 64 tokens; the padding is dropped here."""
        tok = self._out.astype(np.float32).reshape(self.seq_pad, -1)[: self.seq_real]
        cls = tok[0]
        return {"cls": cls, "cls_l2norm": cls / (np.linalg.norm(cls) + 1e-12),
                "registers": tok[1:N_PREFIX], "patch_tokens": tok[N_PREFIX:].reshape(self.grid, self.grid, -1)}

    # -- API -------------------------------------------------------------------------------------

    def embed(self, image_rgb: np.ndarray) -> dict:
        """RGB image -> {"cls": (D,), "cls_l2norm": (D,), "registers": (4, D), "patch_tokens": (g, g, D)},
        float32, already LayerNormed. D = 384 (small) or 768 (base); g = size / 16."""
        self.quantize(self.preprocess(image_rgb))
        self.dispatch()
        return self.postprocess()

    def release(self) -> None:
        """Release the AIPU cores. Skipping this keeps them busy until the process exits."""
        if getattr(self, "ctx", None) is not None:
            self.ctx.release()
            self.ctx = None


def load_model(variant: str = DEFAULT_VARIANT, size: int = DEFAULT_SIZE, cores: int | None = None,
               artifact_dir=None) -> FeatureModel:
    """The compiled model: `base` (default) or `small`, input 512 (default) or 224, and `cores=None`
    for the fastest build or `cores=1` for the 1-core build (four 1-core models can share one card).
    The path defaults to the gitignored compiled_artifacts/ folder that scripts/fetch_artifacts.sh fills."""
    if artifact_dir is None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {sorted(VARIANTS)}, not {variant!r}")
        if size not in SIZES:
            raise ValueError(f"size must be one of {SIZES}, not {size!r}")
        cores = DEFAULT_CORES[(variant, size)] if cores is None else int(cores)
        if cores not in (1, DEFAULT_CORES[(variant, size)]):
            raise ValueError(f"{variant} at {size} has builds for 1 and {DEFAULT_CORES[(variant, size)]} cores, not {cores}")
        artifact_dir = HERE / "compiled_artifacts" / artifact_name(variant, size, cores)
    return FeatureModel(artifact_dir)
