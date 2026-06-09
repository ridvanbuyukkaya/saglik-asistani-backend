import numpy as np
import pickle
import os
import pyodbc
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from sklearn.model_selection import train_test_split
import hashlib
import random
import warnings
import re
warnings.filterwarnings('ignore')

DB_CONFIG = {
    'server': 'localhost',
    'database': 'SaglikDB',
    'driver': '{ODBC Driver 17 for SQL Server}',
    'trusted_connection': 'yes'
}


def get_db_connection():
    try:
        conn_str = (
            f"DRIVER={DB_CONFIG['driver']};"
            f"SERVER={DB_CONFIG['server']};"
            f"DATABASE={DB_CONFIG['database']};"
            f"Trusted_Connection={DB_CONFIG['trusted_connection']};"
        )
        conn = pyodbc.connect(conn_str)
        return conn
    except Exception as e:
        print(f"❌ Veritabanı bağlantı hatası: {e}")
        return None


SYMPTOM_NORMALIZATION = {
    "baş ağrısı": ["baş ağrısı", "kafa ağrısı", "başım ağrıyor", "şiddetli baş ağrısı", "migren", "baş ağrım var"],
    "halsizlik": ["halsizlik", "yorgunluk", "bitkinlik", "güçsüzlük", "dermansızlık", "enerji düşüklüğü"],
    "yorgunluk": ["yorgunluk", "halsizlik", "bitkinlik", "letarji", "çok yorgunum"],
    "ateş": ["ateş", "yüksek ateş", "humma", "ateşlenme", "hararet", "ateşim var"],
    "öksürük": ["öksürük", "kuru öksürük", "balgamlı öksürük", "öksürme", "boğaz kaşıntısı"],
    "kas ağrısı": ["kas ağrısı", "eklem ağrısı", "miyalji", "vücut ağrısı", "kollarım ağrıyor"],
    "bulantı": ["bulantı", "mide bulantısı", "kusma hissi", "mide bulanması"],
    "kusma": ["kusma", "kusturma", "istifra"],
    "ishal": ["ishal", "diyare", "sulu dışkı", "sık tuvalet"],
    "karın ağrısı": ["karın ağrısı", "mide ağrısı", "kramp", "sancı"],
    "nefes darlığı": ["nefes darlığı", "solunum zorluğu", "dispne", "hırıltı"],
    "burun akıntısı": ["burun akıntısı", "rinore", "burun akması", "nazal akıntı"],
    "boğaz ağrısı": ["boğaz ağrısı", "farenjit", "boğaz yanması", "yutkunma zorluğu"],
    "titreme": ["titreme", "üşüme", "tir tir titreme", "soğuk terleme"],
    "iştahsızlık": ["iştahsızlık", "anoreksi", "iştah kaybı", "yemek yememe"],
    "cilt döküntüsü": ["cilt döküntüsü", "döküntü", "kızarıklık", "deri lezyonu"],
    "kilo kaybı": ["kilo kaybı", "zayıflama", "istemsiz kilo kaybı"],
    "morarma": ["morarma", "ekimoz", "çürük", "cilt altı kanama"]
}


def normalize_symptom(symptom):
    """Semptomu normalize eder"""
    if not symptom:
        return None
    s_lower = symptom.lower().strip()
    
    for normalized, variants in SYMPTOM_NORMALIZATION.items():
        for variant in variants:
            if variant in s_lower or s_lower in variant:
                return normalized
    
    s_lower = re.sub(r'[^\w\sğüşıöçĞÜŞİÖÇ]', '', s_lower)
    s_lower = re.sub(r'\s+', ' ', s_lower).strip()
    
    return s_lower if len(s_lower) > 2 else None


def load_diseases_from_db():
    """Veritabanından tüm hastalıkları ve semptomları yükler"""
    conn = get_db_connection()
    if not conn:
        print("❌ Veritabanına bağlanılamadı!")
        return [], {}
    
    try:
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT 
                id, baslik, ozet, nedenler, belirtiler,
                muayene_ve_testler, tedavi, seyir, komplikasyonlar,
                ne_zaman_doktora_basvurulmali, onlem, alternatif_isimler,
                hangi_doktor, [references]
            FROM hastaliklar
            WHERE belirtiler IS NOT NULL 
            AND belirtiler != ''
            AND belirtiler != '[]'
        """)
        
        hastaliklar = cursor.fetchall()
        print(f"📊 {len(hastaliklar)} hastalık bulundu")
        
        diseases = []
        all_symptoms = []
        
        for idx, hastalik in enumerate(hastaliklar):
            hastalik_id = hastalik[0]
            hastalik_adi = hastalik[1].strip() if hastalik[1] else f"Hastalık_{hastalik_id}"
            belirtiler_raw = hastalik[4]
            
            # Belirtileri parse et
            belirtiler = []
            if belirtiler_raw:
                try:
                    if isinstance(belirtiler_raw, str):
                        if belirtiler_raw.startswith('['):
                            belirtiler = json.loads(belirtiler_raw)
                        else:
                            belirtiler = [b.strip() for b in belirtiler_raw.split(',') if b.strip()]
                    elif isinstance(belirtiler_raw, list):
                        belirtiler = belirtiler_raw
                except:
                    belirtiler = []
            
            # Semptomları normalize et
            normalized_symptoms = []
            for s in belirtiler:
                if isinstance(s, str):
                    norm = normalize_symptom(s)
                    if norm:
                        normalized_symptoms.append(norm)
                        all_symptoms.append(norm)
            
            # Benzersiz yap
            normalized_symptoms = list(set(normalized_symptoms))
            
            if normalized_symptoms:
                # Hangi doktor bilgisini parse et
                hangi_doktor = []
                if hastalik[12]:
                    try:
                        if isinstance(hastalik[12], str) and hastalik[12].startswith('['):
                            hangi_doktor = json.loads(hastalik[12])
                        elif isinstance(hastalik[12], list):
                            hangi_doktor = hastalik[12]
                        else:
                            hangi_doktor = [str(hastalik[12])]
                    except:
                        hangi_doktor = [str(hastalik[12])]
                
                diseases.append({
                    "id": idx,  # 0'dan başlayan ID
                    "db_id": hastalik_id,
                    "name": hastalik_adi,
                    "symptoms": normalized_symptoms,
                    "symptom_count": len(normalized_symptoms),
                    "ozet": str(hastalik[2])[:500] if hastalik[2] else f"{hastalik_adi} hakkında detaylı bilgi.",
                    "hangi_doktor": hangi_doktor if hangi_doktor else ["Dahiliye"]
                })
        
        print(f"✅ {len(diseases)} hastalık başarıyla yüklendi")
        print(f"📝 Toplam benzersiz semptom: {len(set(all_symptoms))}")
        
        return diseases
        
    except Exception as e:
        print(f"❌ Veritabanı hatası: {e}")
        import traceback
        traceback.print_exc()
        return []
    finally:
        if conn:
            conn.close()


def calculate_improved_scores(input_symptoms, diseases):
    """İyileştirilmiş puanlama sistemi"""
    input_set = set(input_symptoms)
    input_count = len(input_set)
    
    if input_count == 0:
        return []
    
    results = []
    
    for disease in diseases:
        disease_set = set(disease["symptoms"])
        disease_count = len(disease_set)
        
        matched = input_set & disease_set
        matched_count = len(matched)
        
        if matched_count == 0:
            continue
        
        # Coverage ve Precision
        coverage = matched_count / input_count
        precision = matched_count / disease_count if disease_count > 0 else 0
        
        # Balanced Score (Harmonik ortalama)
        if coverage + precision > 0:
            balanced = 2 * (coverage * precision) / (coverage + precision)
        else:
            balanced = 0
        
        # Kompozit skor
        composite_score = balanced * 100
        
        results.append({
            "hastalik": disease["name"],
            "id": disease["id"],
            "db_id": disease["db_id"],
            "olasilik": round(composite_score, 1),
            "coverage": round(coverage * 100, 1),
            "precision": round(precision * 100, 1),
            "eslesen_semptomlar": list(matched),
            "eslesen_sayisi": matched_count,
            "toplam_semptom": disease_count,
            "kullanici_semptom_sayisi": input_count,
            "hangi_doktor": disease["hangi_doktor"]
        })
    
    results.sort(key=lambda x: x["olasilik"], reverse=True)
    return results

class SymptomDataset(Dataset):
    def __init__(self, diseases, samples_per_disease=5, augment_prob=0.5):
        self.diseases = diseases
        self.samples_per_disease = samples_per_disease
        self.augment_prob = augment_prob
        
        self.samples = []
        for disease in diseases:
            for _ in range(samples_per_disease):
                self.samples.append({
                    "disease_id": disease["id"],
                    "disease_name": disease["name"],
                    "symptoms": disease["symptoms"].copy()
                })
        
        print(f"   Dataset: {len(self.samples)} örnek oluşturuldu")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        item = self.samples[idx]
        
        # Augmentation
        if random.random() < self.augment_prob and len(item["symptoms"]) > 2:
            keep_count = random.randint(2, len(item["symptoms"]))
            symptoms = random.sample(item["symptoms"], keep_count)
        else:
            symptoms = item["symptoms"].copy()
        
        # Normalize et
        cleaned = []
        for s in symptoms:
            norm = normalize_symptom(s)
            if norm:
                cleaned.append(norm)
        
        if not cleaned and symptoms:
            cleaned = symptoms[:2]
        
        return {
            "symptom_texts": cleaned,
            "disease_id": torch.tensor(item["disease_id"], dtype=torch.long),
            "disease_name": item["disease_name"]
        }


def collate_fn(batch):
    symptom_texts = [item["symptom_texts"] for item in batch]
    disease_ids = torch.stack([item["disease_id"] for item in batch])
    disease_names = [item["disease_name"] for item in batch]
    
    return {
        "symptom_texts": symptom_texts,
        "disease_id": disease_ids,
        "disease_name": disease_names
    }


class AttentionPooling(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1)
        )
    
    def forward(self, x, mask):
        weights = self.attention(x).squeeze(-1)
        weights = weights.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(weights, dim=1)
        return (x * weights.unsqueeze(-1)).sum(dim=1)


class HybridSymptomEncoder(nn.Module):
    def __init__(self, hash_bucket_size=10000, learned_vocab_size=5000, 
                 embedding_dim=256, max_symptoms=30):
        super().__init__()
        self.hash_bucket_size = hash_bucket_size
        self.learned_vocab_size = learned_vocab_size
        self.embedding_dim = embedding_dim
        self.max_symptoms = max_symptoms
        
        self.learned_embedding = nn.Embedding(learned_vocab_size, embedding_dim, padding_idx=0)
        self.hash_embedding = nn.Embedding(hash_bucket_size, embedding_dim, padding_idx=0)
        
        self.symptom_to_id = {}
        self.next_id = 1
        
        self.pos_encoding = nn.Parameter(torch.randn(1, max_symptoms, embedding_dim) * 0.01)
        self.attention = nn.MultiheadAttention(embedding_dim, num_heads=4, batch_first=True)
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.attention_pool = AttentionPooling(embedding_dim)
    
    def build_vocabulary(self, frequent_symptoms):
        for symptom in frequent_symptoms[:self.learned_vocab_size - 1]:
            if symptom not in self.symptom_to_id:
                self.symptom_to_id[symptom] = self.next_id
                self.next_id += 1
                if self.next_id >= self.learned_vocab_size:
                    break
        print(f"   ✅ Kelime haznesi: {len(self.symptom_to_id)} semptom")
    
    def hash_symptom(self, symptom):
        hash_bytes = hashlib.md5(symptom.encode('utf-8')).digest()
        hash_int = int.from_bytes(hash_bytes[:4], byteorder='little')
        return hash_int % self.hash_bucket_size
    
    def encode_symptoms(self, symptoms):
        indices = []
        learned_indices = []
        
        for s in symptoms[:self.max_symptoms]:
            indices.append(self.hash_symptom(s.lower()))
            learned_indices.append(self.symptom_to_id.get(s.lower(), 0))
        
        while len(indices) < self.max_symptoms:
            indices.append(0)
            learned_indices.append(0)
        
        return torch.tensor(indices, dtype=torch.long), torch.tensor(learned_indices, dtype=torch.long)
    
    def forward(self, symptom_texts):
        batch_size = len(symptom_texts)
        hash_indices = torch.zeros(batch_size, self.max_symptoms, dtype=torch.long)
        learned_indices = torch.zeros(batch_size, self.max_symptoms, dtype=torch.long)
        
        for i, symptoms in enumerate(symptom_texts):
            h_idx, l_idx = self.encode_symptoms(symptoms)
            hash_indices[i] = h_idx
            learned_indices[i] = l_idx
        
        hash_indices = hash_indices.to(device)
        learned_indices = learned_indices.to(device)
        
        mask = (hash_indices != 0).to(device)
        
        hash_emb = self.hash_embedding(hash_indices)
        learned_emb = self.learned_embedding(learned_indices)
        
        embedded = hash_emb + learned_emb
        embedded = embedded + self.pos_encoding[:, :self.max_symptoms, :]
        
        key_padding_mask = (hash_indices == 0).to(device)
        attn_output, _ = self.attention(embedded, embedded, embedded, 
                                         key_padding_mask=key_padding_mask)
        embedded = embedded + attn_output
        embedded = self.layer_norm(embedded)
        
        pooled = self.attention_pool(embedded, mask)
        return F.normalize(pooled, p=2, dim=1)


class RetrievalModel(nn.Module):
    def __init__(self, num_diseases, hash_bucket_size=10000, 
                 learned_vocab_size=5000, embedding_dim=256, max_symptoms=30):
        super().__init__()
        
        self.num_diseases = num_diseases
        self.embedding_dim = embedding_dim
        
        self.symptom_encoder = HybridSymptomEncoder(
            hash_bucket_size=hash_bucket_size,
            learned_vocab_size=learned_vocab_size,
            embedding_dim=embedding_dim,
            max_symptoms=max_symptoms
        )
        
        self.disease_embedding = nn.Embedding(num_diseases, embedding_dim)
        self.disease_norm = nn.LayerNorm(embedding_dim)
        
        self.temperature = nn.Parameter(torch.tensor(0.1))
    
    def encode_symptoms(self, symptom_texts):
        return self.symptom_encoder(symptom_texts)
    
    def predict(self, symptom_texts, all_disease_ids):
        symptom_emb = self.encode_symptoms(symptom_texts)
        symptom_emb = symptom_emb.unsqueeze(1)
        
        disease_emb = self.disease_embedding(all_disease_ids)
        disease_emb = self.disease_norm(disease_emb)
        disease_emb = F.normalize(disease_emb, p=2, dim=1)
        disease_emb = disease_emb.unsqueeze(0)
        
        similarities = F.cosine_similarity(symptom_emb, disease_emb, dim=2)
        return similarities / self.temperature


class ModelTrainer:
    def __init__(self, model, learning_rate=0.001):
        self.model = model.to(device)
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=50)
        
        self.best_val_acc = 0
        self.best_val_top5 = 0
        
    def compute_accuracy(self, similarities, targets, k=1):
        if k == 1:
            pred = torch.argmax(similarities, dim=1)
            return (pred == targets).float().mean().item()
        else:
            pred_topk = torch.topk(similarities, k, dim=1).indices
            targets = targets.unsqueeze(1)
            return (pred_topk == targets).any(dim=1).float().mean().item()
    
    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0
        total_acc = 0
        total_top5 = 0
        
        for batch in loader:
            symptom_texts = batch["symptom_texts"]
            disease_ids = batch["disease_id"].to(device)
            
            self.optimizer.zero_grad()
            
            all_ids = torch.arange(self.model.num_diseases).to(device)
            similarities = self.model.predict(symptom_texts, all_ids)
            
            loss = F.cross_entropy(similarities, disease_ids)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            total_acc += self.compute_accuracy(similarities, disease_ids, k=1)
            total_top5 += self.compute_accuracy(similarities, disease_ids, k=5)
        
        n = len(loader)
        return total_loss/n, total_acc/n, total_top5/n
    
    def validate(self, loader):
        self.model.eval()
        total_loss = 0
        total_acc = 0
        total_top5 = 0
        
        with torch.no_grad():
            for batch in loader:
                symptom_texts = batch["symptom_texts"]
                disease_ids = batch["disease_id"].to(device)
                
                all_ids = torch.arange(self.model.num_diseases).to(device)
                similarities = self.model.predict(symptom_texts, all_ids)
                
                loss = F.cross_entropy(similarities, disease_ids)
                
                total_loss += loss.item()
                total_acc += self.compute_accuracy(similarities, disease_ids, k=1)
                total_top5 += self.compute_accuracy(similarities, disease_ids, k=5)
        
        n = len(loader)
        return total_loss/n, total_acc/n, total_top5/n
    
    def train(self, train_loader, val_loader, epochs=50):
        print(f"\n📚 EĞİTİM BAŞLIYOR - {epochs} epoch")
        print("="*70)
        
        for epoch in range(epochs):
            train_loss, train_acc, train_top5 = self.train_epoch(train_loader)
            val_loss, val_acc, val_top5 = self.validate(val_loader)
            
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            print(f"Epoch {epoch+1:2d}/{epochs} | LR: {current_lr:.6f}")
            print(f"   Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | Top5: {train_top5:.4f}")
            print(f"   Val   Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | Top5: {val_top5:.4f}")
            
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_val_top5 = val_top5
                self.best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                print(f"   🎉 Yeni en iyi model! (Acc: {val_acc:.4f})")
        
        if hasattr(self, 'best_model_state'):
            self.model.load_state_dict(self.best_model_state)
        
        print("\n✅ EĞİTİM TAMAMLANDI!")
        print(f"   En iyi Validation Accuracy: {self.best_val_acc:.4f} (%{self.best_val_acc*100:.2f})")
        print(f"   En iyi Validation Top-5: {self.best_val_top5:.4f} (%{self.best_val_top5*100:.2f})")


if __name__ == "__main__":
    print("="*70)
    print("🔥 HİBRİT SAĞLIK ASİSTANI - RETRIEVAL MODEL EĞİTİMİ")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🚀 Çalışma cihazı: {device}")
    
    # 1. Verileri yükle
    print("\n📊 Veritabanından veriler yükleniyor...")
    diseases = load_diseases_from_db()
    
    if not diseases:
        print("❌ Veri yüklenemedi!")
        exit()
    
    # 2. Semptom frekanslarını hesapla
    all_symptoms_list = []
    for disease in diseases:
        all_symptoms_list.extend(disease["symptoms"])
    
    symptom_counter = Counter(all_symptoms_list)
    top_symptoms = [s for s, _ in symptom_counter.most_common(5000)]
    print(f"✅ En sık görülen {len(top_symptoms)} semptom belirlendi")
    
    # 3. ÖRNEK BAZLI SPLIT (tüm hastalıklar hem train hem val'de görülür)
    print(f"\n📊 ÖRNEK BAZLI SPLIT:")
    
    # Her hastalıktan örnekler oluştur
    all_samples = []
    for disease in diseases:
        for _ in range(5):  # Her hastalıktan 5 örnek
            all_samples.append({
                "disease_id": disease["id"],
                "disease_name": disease["name"],
                "symptoms": disease["symptoms"].copy()
            })
    
    print(f"   Toplam örnek: {len(all_samples)}")
    
    # Train/validation split (örnek bazlı)
    train_samples, val_samples = train_test_split(
        all_samples, test_size=0.2, random_state=42,
        stratify=[s["disease_id"] for s in all_samples]  # Her hastalıktan eşit oranda
    )
    
    print(f"   Train örnekleri: {len(train_samples)}")
    print(f"   Validation örnekleri: {len(val_samples)}")
    
    train_unique = len(set(s["disease_id"] for s in train_samples))
    val_unique = len(set(s["disease_id"] for s in val_samples))
    print(f"   Train'de benzersiz hastalık: {train_unique}")
    print(f"   Validation'da benzersiz hastalık: {val_unique}")
    
    # 4. Dataset'leri oluştur
    class SimpleDataset(Dataset):
        def __init__(self, samples, augment_prob=0.5):
            self.samples = samples
            self.augment_prob = augment_prob
        
        def __len__(self):
            return len(self.samples)
        
        def __getitem__(self, idx):
            item = self.samples[idx]
            
            if random.random() < self.augment_prob and len(item["symptoms"]) > 2:
                keep_count = random.randint(2, len(item["symptoms"]))
                symptoms = random.sample(item["symptoms"], keep_count)
            else:
                symptoms = item["symptoms"].copy()
            
            cleaned = []
            for s in symptoms:
                norm = normalize_symptom(s)
                if norm:
                    cleaned.append(norm)
            
            if not cleaned and symptoms:
                cleaned = symptoms[:2]
            
            return {
                "symptom_texts": cleaned,
                "disease_id": torch.tensor(item["disease_id"], dtype=torch.long),
                "disease_name": item["disease_name"]
            }
    
    train_dataset = SimpleDataset(train_samples, augment_prob=0.6)
    val_dataset = SimpleDataset(val_samples, augment_prob=0.0)
    
    # 5. Model parametreleri
    HASH_BUCKET_SIZE = 10000
    LEARNED_VOCAB_SIZE = 5000
    EMBEDDING_DIM = 256
    MAX_SYMPTOMS = 30
    NUM_DISEASES = len(diseases)
    
    print(f"\n🔧 MODEL KONFİGÜRASYONU:")
    print(f"   Hash bucket: {HASH_BUCKET_SIZE}")
    print(f"   Learned vocab: {LEARNED_VOCAB_SIZE}")
    print(f"   Embedding: {EMBEDDING_DIM}")
    print(f"   Max symptoms: {MAX_SYMPTOMS}")
    print(f"   Toplam hastalık sayısı: {NUM_DISEASES}")
    
    # 6. Model oluştur
    model = RetrievalModel(
        num_diseases=NUM_DISEASES,
        hash_bucket_size=HASH_BUCKET_SIZE,
        learned_vocab_size=LEARNED_VOCAB_SIZE,
        embedding_dim=EMBEDDING_DIM,
        max_symptoms=MAX_SYMPTOMS
    )
    
    model.symptom_encoder.build_vocabulary(top_symptoms)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n📊 Toplam parametre: {total_params:,}")
    
    # 7. DataLoader
    num_workers = 4 if device.type == 'cuda' else 0
    train_loader = DataLoader(
        train_dataset, batch_size=64, shuffle=True,
        collate_fn=collate_fn, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=64, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers
    )
    
    print(f"\n📊 VERİ SETLERİ:")
    print(f"   Eğitim: {len(train_dataset)} örnek")
    print(f"   Validation: {len(val_dataset)} örnek")
    
    # 8. Eğitim
    trainer = ModelTrainer(model, learning_rate=0.001)
    trainer.train(train_loader, val_loader, epochs=50)
    
    # 9. Modeli kaydet
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, "retrieval_model_v3.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'num_diseases': NUM_DISEASES,
            'hash_bucket_size': HASH_BUCKET_SIZE,
            'learned_vocab_size': LEARNED_VOCAB_SIZE,
            'embedding_dim': EMBEDDING_DIM,
            'max_symptoms': MAX_SYMPTOMS
        },
        'diseases': diseases,
        'best_val_accuracy': trainer.best_val_acc,
        'best_val_top5': trainer.best_val_top5,
        'top_symptoms': top_symptoms
    }, model_path)
    
    print(f"\n✅ Model kaydedildi: {model_path}")
    
    # 10. Test tahmini
    print("\n" + "="*70)
    print("🎯 TEST TAHMİNİ")
    print("="*70)
    
    test_symptoms = ["ateş", "öksürük", "baş ağrısı", "halsizlik", "kas ağrısı", "yorgunluk"]
    normalized_test = [normalize_symptom(s) for s in test_symptoms if normalize_symptom(s)]
    
    print(f"\n📋 Test semptomları ({len(normalized_test)} adet): {normalized_test}")
    
    predictions = calculate_improved_scores(normalized_test, diseases)
    
    print(f"\n🎯 TAHMİN EDİLEN HASTALIKLAR:")
    print("-" * 70)
    
    for i, pred in enumerate(predictions[:5], 1):
        print(f"\n{i}. {pred['hastalik']}")
        print(f"   🎯 Skor: %{pred['olasilik']}")
        print(f"   📊 Eşleşen: {pred['eslesen_sayisi']}/{pred['kullanici_semptom_sayisi']} semptom")
        print(f"   📊 Hastalık semptomları: {pred['toplam_semptom']} adet")
        print(f"   📊 Coverage: %{pred['coverage']} | Precision: %{pred['precision']}")
    
    print("\n" + "="*70)
    print("🎉 MODEL EĞİTİMİ TAMAMLANDI!")
    print("="*70)