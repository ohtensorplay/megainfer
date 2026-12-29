# megainfer-recipes (`megainfer_recipes`)

Optional Layer 3 inference and edge-export recipes hosted inside `megaInfer/recipes/` and strictly isolated from core `src/megainfer/` (`TokenRuntime`):

- `megainfer_recipes.diffusion`: `DiffusionEngine` (DiT, UNet2D, Block-dLLM, Avatar)
- `megainfer_recipes.embodied`: `DualSystemPolicyRuntime`, `PolicyStreamCodec`, ONNX/TensorRT edge exporters (`export_embodied_bundle`, `export_embodied_trt_engine`)
- `megainfer_recipes.physics`: `PhysicsFieldRuntime`, `FieldStreamCodec`
- `megainfer_recipes.cua`: `CUARuntimeSession`, `VisualContextWindow`, `CUAFrameCodec`

## Install (editable)

```bash
pip install --no-build-isolation --no-deps -e ./recipes
```
