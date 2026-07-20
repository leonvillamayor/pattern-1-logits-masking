pipe = StableDiffusionImg2ImgPipeline.from_pretrained(...)
depth = DepthEstimator().control_image   # estimación 3D de la escena
out = pipe(prompt="Star Wars poster...", image=style_image, control_image=depth)