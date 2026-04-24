from diffusers import DiffusionPipeline
import os
import torch
from flask import Flask, render_template, request, send_file
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from fpdf import FPDF

# =================================
# CONFIG
# =================================

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
LORA_MODEL = "trained_story_model_fast"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_FOLDER = "static/images"
PDF_FILE = "story_book.pdf"

os.makedirs(IMAGE_FOLDER, exist_ok=True)

# =================================
# FLASK
# =================================

app = Flask(__name__)

# =================================
# LOAD STORY MODEL
# =================================

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32   # CPU safe
)

print("Loading trained LoRA model...")
model = PeftModel.from_pretrained(base_model, LORA_MODEL)

model.to(DEVICE)
model.eval()

# =================================
# LOAD IMAGE MODEL
# =================================

print("Loading image model...")

pipe = DiffusionPipeline.from_pretrained(
    "SimianLuo/LCM_Dreamshaper_v7",
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
)

pipe = pipe.to(DEVICE)

# =================================
# GLOBAL VARIABLES
# =================================

story_text = ""
user_prompt = ""
generated_images = []

# =================================
# STORY GENERATION
# =================================


def generate_story(prompt):

    instruction = f"""
Write a medium-length children's story.

Requirements:
- 3 to 5 paragraphs
- Clear beginning, middle, and ending
- Around 150–200 words
- Finish with a moral

Story idea: {prompt}

Story:
"""

    inputs = tokenizer(
        instruction,
        return_tensors="pt",
        truncation=True,
        max_length=256
    ).to(DEVICE)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=400,
            temperature=0.85,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )

    text = tokenizer.decode(output[0], skip_special_tokens=True)
    story = text.split("Story:")[-1].strip()

    if "moral" not in story.lower():
        story += "\n\nMoral: Intelligence and courage help overcome challenges."

    return story

# =================================
# IMAGE GENERATION
# =================================


def generate_images(prompt):

    global generated_images
    generated_images = []

    image_prompt = f"""
    children's storybook illustration,
    cute cartoon animals,
    colorful forest background,
    kids book style,
    {prompt}
    """

    for i in range(2):

        image = pipe(
            image_prompt,
            num_inference_steps=4,
            guidance_scale=1.5
        ).images[0]

        filename = f"image_{i}.png"
        path = os.path.join(IMAGE_FOLDER, filename)

        image.save(path)
        generated_images.append(filename)

# =================================
# PDF GENERATION (FIXED)
# =================================


def create_pdf():

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Title
    pdf.add_page()
    pdf.set_font("Arial", size=16)
    pdf.cell(0, 10, "My Story Book", ln=True, align="C")

    pdf.ln(5)

    pdf.set_font("Arial", size=12)

    # ✅ FIX Unicode issue
    safe_text = story_text.encode("latin-1", "replace").decode("latin-1")

    pdf.multi_cell(0, 8, safe_text)

    # Add images
    for img in generated_images:
        pdf.add_page()
        path = os.path.join(IMAGE_FOLDER, img)
        pdf.image(path, x=10, y=30, w=180)

    pdf.output(PDF_FILE)

# =================================
# ROUTES
# =================================


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/index")
def index():
    return render_template("index.html")


@app.route("/generate")
def generate():
    return render_template("generate.html")


@app.route("/generate_story", methods=["POST"])
def generate_story_route():

    global story_text, user_prompt

    user_prompt = request.form["prompt"]
    story_text = generate_story(user_prompt)

    return render_template(
        "story.html",
        story=story_text,
        images=None
    )


@app.route("/generate_images", methods=["POST"])
def generate_images_route():

    generate_images(user_prompt)

    return render_template(
        "story.html",
        story=story_text,
        images=generated_images
    )


@app.route("/download")
def download():

    create_pdf()

    return send_file(
        PDF_FILE,
        as_attachment=True
    )

# =================================
# RUN
# =================================


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
