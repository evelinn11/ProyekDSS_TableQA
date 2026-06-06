import sys
import os
import json

# Memastikan Python bisa membaca direktori utama TableQAKit
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model import turbo
from infer import turboICL
from dataset import GPTDataSet  

# Class kustom untuk menjembatani format WTQ JSON ke mesin ICL
class WTQCustomDataset(GPTDataSet):
    def read_data(self, data_path: str):
        print(f"Membaca dataset dari: {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
            
        # ==========================================
        # INTERVENSI: Batasi hanya 5 soal untuk testing
        raw_data = raw_data[:5] 
        # ==========================================

        formatted_data = []
        for i, item in enumerate(raw_data):
            # Menggabungkan header dan baris data agar sesuai permintaan turboICL
            table_rows = [item['table']['header']] + item['table']['rows']
            
            formatted_data.append({
                "id": f"wtq-{i}",
                "question": item['question'],
                "texts": [],  # WTQ tidak punya paragraf ekstra, hanya tabel
                "rows": table_rows
            })
        return formatted_data

    def read_demos(self, demo_path: str):
        # Pengujian Zero-Shot, kembalikan list kosong
        return []

# ==============================================================================
# Path absolut ke file JSON dari HuggingFace yang sudah kamu tentukan
# ==============================================================================
target_json_path = "/Users/evelinalim/TableQAKit/TableQAKit/icl/datasets/test.json" 

# 1. Inisialisasi Custom Dataset
dataset = WTQCustomDataset(data_path=target_json_path, demo_path=None)

# 2. Inisialisasi Model (Mengarahkan ke Ollama Llama 3 yang ada di localhost)
model = turbo(key="sk-local-dummy-key")

# 3. Setup Inference
infer = turboICL(model=model, dataset=dataset)

# 4. Eksekusi dengan metode Chain-of-Thought
demo_prefix = "Read the following text and table, and then write python code to answer the question:"
infer.infer(
    demo_prefix=demo_prefix,
    cot_trigger=None,
    answer_trigger="#Python\n"
)