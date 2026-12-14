import time
import torch
from diffusers import FluxPipeline

t0 = time.time()
pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()          # parts wait in RAM, move to the GPU when needed
print(f"loaded in {time.time() - t0:.0f}s")

prompt = ("A glossy cherry ice cream cone floating on a hot pink background, cartoon illustration, "
          "bold clean outlines, flat colours, subject in the upper two-thirds, empty space at the bottom")

t0 = time.time()
image = pipe(prompt, num_inference_steps=4, guidance_scale=0.0,
             width=1024, height=1024, max_sequence_length=256,
             generator=torch.Generator("cpu").manual_seed(42)).images[0]
print(f"generated in {time.time() - t0:.0f}s")
image.save("test.png")