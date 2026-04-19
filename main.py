from fastapi import FastAPI, File, UploadFile, HTTPException 
from fastapi.middleware.cors import CORSMiddleware 
from PIL import Image 
import torch 
import torchvision.transforms as T 
import io 
from model import ZahnEckeClassifier 
from transformers import CLIPProcessor, CLIPModel

#Creating the actual web application
app = FastAPI(title="ZahnEcke API") 

#allowing requests from different sources
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
) 

CLASS_NAMES = ["caries","cavity","gingivitis","healthy","plaque"] 

TRANSFORM = T.Compose([
    T.Resize((224,224)),
    T.ToTensor(), 
    #Scaling pixels values to global statistics of the imagenet datasets
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]), #specific imagenet constants as resnet was trained on imagenet
])

device = torch.device("cpu") 
model = ZahnEckeClassifier(num_classes=5).to(device)
#loading saved weights
model.load_state_dict(
    torch.load("best_model_resnet_zahnecke.pth", map_location=device) #loading model in CPU
)
model.eval() 
print("model loaded successfully")

#CLIP prompts for zero-shot teeth validation
TEETH_PROMPTS = [
    "a photo of human teeth",
    "a dental photo showing teeth",
    "an image of teeth and gums",
    "a close-up of a mouth with teeth",
]
NOT_TEETH_PROMPTS = [
    "a photo of a landscape",
    "a photo of food",
    "a photo of a person's face",
    "a photo of an animal",
    "a random image with no teeth",
    "a photo of a car or object",
]
ALL_PROMPTS = TEETH_PROMPTS + NOT_TEETH_PROMPTS
TEETH_INDICES = list(range(len(TEETH_PROMPTS)))

#minimum score for an image to be considered a teeth image
CLIP_THRESHOLD = 0.25

#loading CLIP model for image validation
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()
print("clip model loaded successfully")


def is_teeth_image(image: Image.Image) -> tuple[bool, float]:
    inputs = clip_processor(
        text=ALL_PROMPTS,
        images=image,
        return_tensors="pt",
        padding=True
    )
    with torch.no_grad():
        outputs = clip_model(**inputs)
        #converting logits to probabilities across all prompts
        probs = outputs.logits_per_image.softmax(dim=1)[0]

    #summing probabilities of all teeth prompts
    teeth_score = sum(probs[i].item() for i in TEETH_INDICES)
    return teeth_score >= CLIP_THRESHOLD, round(teeth_score, 4)


@app.get("/health")
async def health(): 
    return {"status": "ok", "model": "ZahnEckeClassifier"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)): 
    print(f"Received file: {file.filename}, content_type: {file.content_type}")
    
    if file is None:
        raise HTTPException(status_code=400, detail="No file uploaded")
    
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    #reading contents of the file
    contents = await file.read() 
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    #validating that the image contains teeth before running the classifier
    valid, teeth_score = is_teeth_image(image)
    print(f"CLIP score: {teeth_score} | Valid: {valid}")

    if not valid:
        return {"error": "Please provide an image of your teeth"}

    tensor = TRANSFORM(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor) #passing image through model.py code
        probs = torch.softmax(logits, dim=1)[0] #turning logits into probabilities using softmax
        pred_idx = int(probs.argmax()) #index of the highest probability
        #formatting into percentage
        confidence = round(float(probs[pred_idx]) * 100, 1)

    #converting into JSON
    return {
        "condition": CLASS_NAMES[pred_idx],
        "confidence": confidence, 
        "all_probabilities": {
            cls: round(float(probs[i]) * 100, 1)
            for i, cls in enumerate(CLASS_NAMES)
        }
    }