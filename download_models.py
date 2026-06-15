import os
from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification

def download_and_save(model_name, local_dir, is_transformer=True):
    print(f"Downloading {model_name} to {local_dir}...")
    os.makedirs(local_dir, exist_ok=True)
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(local_dir)
    print(f"  - Tokenizer saved")
    
    if is_transformer:
        config = AutoConfig.from_pretrained(model_name, num_labels=3)
        config.save_pretrained(local_dir)
        
        model = AutoModelForSequenceClassification.from_pretrained(model_name, config=config)
        model.save_pretrained(local_dir)
        print(f"  - Model and config saved")

def main():
    models = {
        'arabert': 'aubmindlab/bert-base-arabertv02-twitter',
        'normal_arabert': 'aubmindlab/bert-base-arabertv02',
        'marbert': 'UBC-NLP/MARBERT',
    }
    
    for name, hf_id in models.items():
        download_and_save(hf_id, f"local_models/{name}", is_transformer=True)
        
    download_and_save('aubmindlab/bert-base-arabertv02-twitter', f"local_models/bilstm", is_transformer=False)
        
    print("All models and tokenizers downloaded successfully.")

if __name__ == "__main__":
    main()
