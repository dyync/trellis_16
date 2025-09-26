import gradio as gr
import numpy as np
from PIL import Image
from trellis import TrellisImageTo3DPipeline  # Ensure this module is available

def run_pipeline(image):
    pipeline = TrellisImageTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-image-large")
    pipeline.cuda()
    try:
        pipeline.preprocess_image(Image.fromarray(np.zeros((512, 512, 3), dtype=np.uint8)))  # Preload rembg
    except Exception as e:
        print("Preload failed:", e)
    return pipeline(image)

demo = gr.Interface(fn=run_pipeline, inputs="image", outputs="text")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
