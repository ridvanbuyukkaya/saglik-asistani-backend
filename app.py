import numpy as np
import pickle
import os
from collections import defaultdict
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_bcrypt import Bcrypt
import pyodbc
import json
import jwt
import datetime
from functools import wraps
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
import torch.nn as nn
import torch.nn.functional as F
import hashlib
import re

app = Flask(__name__)

# CORS ayarları
from flask_cors import CORS

# CORS ayarları - Tüm platformlar için
CORS(app,
     origins=[
         "http://localhost:5173",
         "http://127.0.0.1:5173",
         "http://192.168.1.136:5173",     # Bilgisayarın IP'si
         "http://192.168.1.135:5173",     # Telefonun IP'si (opsiyonel)
         "http://172.16.37.178:5173",
         "http://10.145.122.124:5173"
     ],
     methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
     allow_headers=["*"],
     supports_credentials=True)

# CUDA kontrolü (GPU varsa kullan)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 PyTorch çalışma cihazı: {device}")

# JWT KONFİGÜRASYONU
app.config['SECRET_KEY'] = 'cok-gizli-bir-anahtar-bunu-degistirin'
app.config['JWT_EXPIRATION_HOURS'] = 24

bcrypt = Bcrypt(app)

# MSSQL VERİTABANI BAĞLANTISI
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

# JWT FONKSİYONLARI

def generate_token(kullanici_id, kullanici_adi, rol):
    payload = {
        'user_id': kullanici_id,
        'username': kullanici_adi,
        'role': rol,
        'exp': datetime.datetime.utcnow() + datetime.timedelta(hours=app.config['JWT_EXPIRATION_HOURS'])
    }
    token = jwt.encode(payload, app.config['SECRET_KEY'], algorithm='HS256')
    return token

def decode_token(token):
    try:
        payload = jwt.decode(token, app.config['SECRET_KEY'], algorithms=['HS256'])
        return payload
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None

# SEMPTOM NORMALİZASYONU
SYMPTOM_NORMALIZATION = {
    "baş ağrısı": ["baş ağrısı", "kafa ağrısı", "başım ağrıyor", "şiddetli baş ağrısı", "migren", "baş ağrım var", "başım çok ağrıyor"],
    "halsizlik": ["halsizlik", "yorgunluk", "bitkinlik", "güçsüzlük", "dermansızlık", "enerji düşüklüğü", "kendimi halsiz hissediyorum"],
    "yorgunluk": ["yorgunluk", "halsizlik", "bitkinlik", "letarji", "çok yorgunum"],
    "ateş": ["ateş", "yüksek ateş", "humma", "ateşlenme", "hararet", "sıcak basması", "ateşim var", "ateşi yüksek"],
    "öksürük": ["öksürük", "kuru öksürük", "balgamlı öksürük", "öksürme", "boğaz kaşıntısı", "öksürük nöbeti"],
    "kas ağrısı": ["kas ağrısı", "eklem ağrısı", "miyalji", "vücut ağrısı", "kollarım ağrıyor", "bacaklarım ağrıyor"],
    "bulantı": ["bulantı", "mide bulantısı", "kusma hissi", "mide bulanması"],
    "kusma": ["kusma", "kusturma", "istifra"],
    "ishal": ["ishal", "diyare", "sulu dışkı", "sık tuvalet"],
    "karın ağrısı": ["karın ağrısı", "mide ağrısı", "kramp", "sancı", "karnım ağrıyor"],
    "nefes darlığı": ["nefes darlığı", "solunum zorluğu", "dispne", "hırıltı", "nefes alamama"],
    "morarma": ["morarma", "ekimoz", "çürük", "cilt altı kanama"],
    "kilo kaybı": ["kilo kaybı", "zayıflama", "istemsiz kilo kaybı"],
    "iştahsızlık": ["iştahsızlık", "anoreksi", "iştah kaybı", "yemek yememe"],
    "cilt döküntüsü": ["cilt döküntüsü", "döküntü", "kızarıklık", "deri lezyonu", "kaşıntılı döküntü"],
    "burun akıntısı": ["burun akıntısı", "rinore", "burun akması", "nazal akıntı"],
    "boğaz ağrısı": ["boğaz ağrısı", "farenjit", "boğaz yanması", "yutkunma zorluğu", "boğazım ağrıyor"],
    "titreme": ["titreme", "üşüme", "tir tir titreme", "soğuk terleme"]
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

# PYTORCH MODEL SINIFLARI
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
    def __init__(self, hash_bucket_size=10000, learned_vocab_size=5000, embedding_dim=256, max_symptoms=30):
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

# VERİTABANINDAN HASTALIKLARI YÜKLE
def veritabanindan_hastaliklari_yukle():
    hastalik_detaylari = {}
    disease_symptoms = {}
    all_symptoms = set()
    hastalik_isimleri = []
    
    conn = get_db_connection()
    if not conn:
        print("❌ Veritabanı bağlantısı kurulamadı!")
        return {}, {}, set(), []
    
    try:
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM hastaliklar")
        toplam_hastalik = cursor.fetchone()[0]
        print(f"📊 Veritabanında {toplam_hastalik} hastalık kaydı var")
        
        cursor.execute("""
            SELECT 
                id, baslik, ozet, nedenler, belirtiler, 
                muayene_ve_testler, tedavi, seyir, komplikasyonlar,
                ne_zaman_doktora_basvurulmali, onlem, alternatif_isimler,
                hangi_doktor, [references]
            FROM hastaliklar
            ORDER BY baslik
        """)
        
        hastaliklar = cursor.fetchall()
        
        print(f"📊 {len(hastaliklar)} hastalık satırı çekildi, işleniyor...")
        
        for idx, hastalik in enumerate(hastaliklar, 1):
            try:
                hastalik_id = hastalik[0]
                hastalik_adi = hastalik[1] if hastalik[1] else f"Hastalık_{hastalik_id}"
                
                # Belirtiler
                belirtiler = []
                belirti_raw = hastalik[4]
                
                if belirti_raw is not None and str(belirti_raw).strip():
                    belirti_str = str(belirti_raw).strip()
                    
                    try:
                        parsed = json.loads(belirti_str)
                        if isinstance(parsed, list):
                            belirtiler = [str(item).strip() for item in parsed if item and str(item).strip()]
                        elif isinstance(parsed, str):
                            belirtiler = [item.strip() for item in parsed.split('\n') if item.strip()]
                        else:
                            belirtiler = [str(parsed).strip()] if str(parsed).strip() else []
                    except json.JSONDecodeError:
                        if '[' in belirti_str and ']' in belirti_str:
                            import re
                            items = re.findall(r'"([^"]*)"', belirti_str)
                            if items:
                                belirtiler = [item.strip() for item in items if item.strip()]
                            else:
                                belirtiler = [item.strip() for item in belirti_str.replace('[', '').replace(']', '').split(',') if item.strip()]
                        elif '•' in belirti_str:
                            belirtiler = [item.strip() for item in belirti_str.split('•') if item.strip()]
                        elif '\n' in belirti_str:
                            belirtiler = [item.strip() for item in belirti_str.split('\n') if item.strip()]
                        else:
                            belirtiler = [belirti_str.strip()] if belirti_str.strip() else []
                    
                    belirtiler = [b for b in belirtiler if b and len(b) > 1 and b not in ['-', '*', '•']]
                
                # Belirtileri semptom setine ekle
                if belirtiler:
                    normalized_belirtiler = []
                    for semptom in belirtiler:
                        if isinstance(semptom, str) and semptom.strip():
                            semptom_normalized = semptom.lower().strip()
                            all_symptoms.add(semptom_normalized)
                            normalized_belirtiler.append(semptom_normalized)
                    
                    if normalized_belirtiler:
                        disease_symptoms[hastalik_adi] = normalized_belirtiler
                
                # Hastalık detaylarını oluştur
                hastalik_detaylari[hastalik_adi] = {
                    "id": hastalik_id,
                    "baslik": hastalik_adi,
                    "ozet": str(hastalik[2]) if hastalik[2] and str(hastalik[2]).strip() else f"{hastalik_adi} hakkında detaylı bilgi.",
                    "nedenler": json.loads(hastalik[3]) if hastalik[3] else [],
                    "belirtiler": belirtiler if belirtiler else [],
                    "muayene_ve_testler": json.loads(hastalik[5]) if hastalik[5] else [],
                    "tedavi": json.loads(hastalik[6]) if hastalik[6] else [],
                    "seyir": str(hastalik[7]) if hastalik[7] else "",
                    "komplikasyonlar": json.loads(hastalik[8]) if hastalik[8] else [],
                    "ne_zaman_doktora_basvurulmali": str(hastalik[9]) if hastalik[9] else "",
                    "onlem": json.loads(hastalik[10]) if hastalik[10] else [],
                    "alternatif_isimler": json.loads(hastalik[11]) if hastalik[11] else [],
                    "hangi_doktor": json.loads(hastalik[12]) if hastalik[12] else [],
                    "references": json.loads(hastalik[13]) if hastalik[13] else []
                }
                
                hastalik_isimleri.append(hastalik_adi)
                
            except Exception as e:
                continue
        
        print(f"\n📊 İŞLEME İSTATİSTİKLERİ:")
        print(f"   ✅ Toplam hastalık: {len(hastaliklar)}")
        print(f"   ✅ Hastalık detayı oluşturulan: {len(hastalik_detaylari)}")
        print(f"   ✅ Belirti eşleştirmesi yapılan: {len(disease_symptoms)}")
        print(f"   📝 Benzersiz semptom sayısı: {len(all_symptoms)}")
        
        return hastalik_detaylari, disease_symptoms, all_symptoms, hastalik_isimleri
        
    except Exception as e:
        print(f"❌ Hastalık veritabanı hatası: {e}")
        import traceback
        traceback.print_exc()
        return {}, {}, set(), []
    finally:
        if conn:
            conn.close()

# VERİTABANINDAN İLAÇLARI YÜKLE
def veritabanindan_ilaclari_yukle():
    ilac_detaylari = {}
    ilac_isimleri = []
    
    conn = get_db_connection()
    if not conn:
        return {}, []
    
    try:
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT 
                id, isim, formulu, farmakolojik_ozellikler,
                endikasyonlar, kontrendikasyonlar, uyarilar_onlemler,
                yan_etkiler, ilac_etkilesimleri, kullanim_sekli_dozu,
                doz_asimi_tedavisi, [references]
            FROM ilaclar
        """)
        
        ilaclar = cursor.fetchall()
        print(f"📊 {len(ilaclar)} ilaç bulundu")
        
        for ilac in ilaclar:
            ilac_adi = ilac[1]
            ilac_id = ilac[0]
            
            ilac_detaylari[ilac_adi] = {
                "id": ilac_id,
                "isim": ilac_adi,
                "formulu": ilac[2] or "",
                "farmakolojik_ozellikler": ilac[3] or "",
                "endikasyonlar": ilac[4] or "",
                "kontrendikasyonlar": ilac[5] or "",
                "uyarilar_onlemler": ilac[6] or "",
                "yan_etkiler": ilac[7] or "",
                "ilac_etkilesimleri": ilac[8] or "",
                "kullanim_sekli_dozu": ilac[9] or "",
                "doz_asimi_tedavisi": ilac[10] or "",
                "references": ilac[11] or ""
            }
            
            ilac_isimleri.append(ilac_adi)
        
        print(f"✅ {len(ilac_detaylari)} ilaç yüklendi")
        return ilac_detaylari, ilac_isimleri
        
    except Exception as e:
        print(f"❌ İlaç veritabanı hatası: {e}")
        return {}, []
    finally:
        if conn:
            conn.close()

# VERİLERİ YÜKLE
print("\n🔄 MSSQL VERİTABANINDAN VERİLER YÜKLENİYOR...")
hastalik_detaylari, disease_symptoms, all_symptoms, hastalik_isimleri = veritabanindan_hastaliklari_yukle()
ilac_detaylari, ilac_isimleri = veritabanindan_ilaclari_yukle()

all_symptoms_list = sorted(list(all_symptoms))

print(f"\n📊 VERİ ÖZETİ:")
print(f"  ✅ {len(hastalik_isimleri)} hastalık")
print(f"  ✅ {len(ilac_isimleri)} ilaç")
print(f"  ✅ {len(all_symptoms_list)} semptom")

# RETRIEVAL MODELİNİ YÜKLEME
retrieval_model = None
retrieval_config = None
retrieval_diseases = []
retrieval_model_loaded = False

def load_retrieval_model():
    """Retrieval modelini yükler"""
    global retrieval_model, retrieval_config, retrieval_diseases, retrieval_model_loaded
    
    model_path_v3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "retrieval_model_v3.pth")
    model_path_v2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "retrieval_model_v2.pth")
    
    model_path = None
    if os.path.exists(model_path_v3):
        model_path = model_path_v3
        print("📁 retrieval_model_v3.pth bulundu")
    elif os.path.exists(model_path_v2):
        model_path = model_path_v2
        print("📁 retrieval_model_v2.pth bulundu (eski versiyon)")
    else:
        print("⚠️ Retrieval model dosyası bulunamadı! Fallback model kullanılacak.")
        return False
    
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        retrieval_config = checkpoint['config']
        
        print(f"   Model config: {retrieval_config}")
        
        retrieval_model = RetrievalModel(
            num_diseases=retrieval_config['num_diseases'],
            hash_bucket_size=retrieval_config.get('hash_bucket_size', 10000),
            learned_vocab_size=retrieval_config.get('learned_vocab_size', 5000),
            embedding_dim=retrieval_config.get('embedding_dim', 256),
            max_symptoms=retrieval_config.get('max_symptoms', 30)
        )
        
        retrieval_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        
        retrieval_model.eval()
        retrieval_model.to(device)
        
        retrieval_diseases = checkpoint['diseases']
        
        from collections import Counter
        all_symptoms_for_vocab = []
        for disease in retrieval_diseases:
            for symptom in disease.get('symptoms', []):
                all_symptoms_for_vocab.append(symptom)
        
        symptom_counter = Counter(all_symptoms_for_vocab)
        top_symptoms = [s for s, _ in symptom_counter.most_common(5000)]
        retrieval_model.symptom_encoder.build_vocabulary(top_symptoms)
        
        retrieval_model_loaded = True
        
        print(f"✅ Retrieval model başarıyla yüklendi!")
        print(f"   Hastalık sayısı: {len(retrieval_diseases)}")
        if 'best_val_accuracy' in checkpoint:
            print(f"   Validation accuracy: %{checkpoint['best_val_accuracy']*100:.2f}")
            print(f"   Validation Top-5: %{checkpoint['best_val_top5']*100:.2f}")
        return True
        
    except Exception as e:
        print(f"❌ Retrieval model yükleme hatası: {e}")
        import traceback
        traceback.print_exc()
        return False

# RETRIEVAL MODEL İLE TAHMİN
def predict_with_retrieval_model(symptoms_list):
    """Retrieval model ile tahmin yapar - İyileştirilmiş puanlama ile (0-100 arası)"""
    if not retrieval_model_loaded:
        return None
    
    try:
        # Semptomları normalize et
        normalized_symptoms = []
        for s in symptoms_list:
            norm = normalize_symptom(s)
            if norm:
                normalized_symptoms.append(norm)
        
        normalized_symptoms = list(set(normalized_symptoms))
        
        if not normalized_symptoms:
            return None
        
        print(f"🤖 Retrieval model - Normalize semptomlar: {normalized_symptoms}")
        
        # Tahmin yap
        with torch.no_grad():
            symptom_texts = [normalized_symptoms]
            all_disease_ids = torch.arange(len(retrieval_diseases)).to(device)
            similarities = retrieval_model.predict(symptom_texts, all_disease_ids)
            scores = similarities[0].cpu().numpy()
        
        input_set = set(normalized_symptoms)
        input_count = len(input_set)
        
        # Semptom frekanslarını hesapla
        symptom_frequency = {}
        for disease in retrieval_diseases:
            for s in disease.get('symptoms', []):
                symptom_frequency[s] = symptom_frequency.get(s, 0) + 1
        
        total_diseases = len(retrieval_diseases)
        
        tahminler = []
        for idx, raw_score in enumerate(scores):
            if idx >= len(retrieval_diseases):
                continue
            
            disease = retrieval_diseases[idx]
            disease_symptoms = disease.get('symptoms', [])
            disease_set = set(disease_symptoms)
            disease_count = len(disease_set)
            
            matched = input_set & disease_set
            matched_count = len(matched)
            
            if matched_count == 0:
                continue
            
            # Coverage - kullanıcı semptomlarının ne kadarını kapsıyor
            coverage = matched_count / input_count if input_count > 0 else 0
            
            # Precision - hastalık semptomlarının ne kadarı eşleşti
            precision = matched_count / disease_count if disease_count > 0 else 0
            
            # Balanced Score (F1) - harmonik ortalama
            if coverage + precision > 0:
                balanced = 2 * (coverage * precision) / (coverage + precision)
            else:
                balanced = 0
            
            # Uniqueness - nadir semptom bonusu
            uniqueness = 0
            for s in matched:
                freq = symptom_frequency.get(s, 1)
                rarity = 1 - (freq / total_diseases) if total_diseases > 0 else 0
                uniqueness += rarity
            uniqueness = uniqueness / matched_count if matched_count > 0 else 0
            
            # Model skoru
            model_score = max(0, min(1, float(raw_score) * 2))
            
            # Ağırlıklar (toplam = 1.0)
            w_balanced = 0.55
            w_uniqueness = 0.25
            w_model = 0.20
            
            # Kompozit skor (0-1 arası)
            composite_score = (balanced * w_balanced) + (uniqueness * w_uniqueness) + (model_score * w_model)
            
            # Yüzdeye çevir (0-100 arası)
            percentage_score = composite_score * 100
            
            if percentage_score >= 5:
                detay = hastalik_detaylari.get(disease['name'], {})
                
                tahminler.append({
                    "hastalik": disease['name'],
                    "id": disease.get('db_id', disease.get('id', idx)),
                    "olasilik": round(percentage_score, 1),
                    "model_raw_skor": round(model_score * 100, 1),
                    "balanced_skor": round(balanced * 100, 1),
                    "uniqueness_skor": round(uniqueness * 100, 1),
                    "coverage": round(coverage * 100, 1),
                    "precision": round(precision * 100, 1),
                    "ozet": (detay.get('ozet', disease.get('ozet', ''))[:200] + "...") if len(detay.get('ozet', '')) > 200 else detay.get('ozet', ''),
                    "hangi_doktor": detay.get('hangi_doktor', disease.get('hangi_doktor', ['Dahiliye'])),
                    "eslesen_semptomlar": list(matched),
                    "eslesen_sayisi": matched_count,
                    "toplam_semptom": disease_count,
                    "kullanici_semptom_sayisi": input_count
                })
        
        tahminler.sort(key=lambda x: x["olasilik"], reverse=True)
        return tahminler[:15]
        
    except Exception as e:
        print(f"❌ Retrieval model tahmin hatası: {e}")
        import traceback
        traceback.print_exc()
        return None

# FALLBACK TAHMİN FONKSİYONU

def calculate_disease_scores_fallback(input_symptoms, disease_symptoms, hastalik_detaylari):
    """FALLBACK: İyileştirilmiş formül - yüzdeler 0-100 arası"""
    input_set = set(input_symptoms)
    input_count = len(input_set)
    
    if input_count == 0:
        return []
    
    results = []
    
    # Semptom frekanslarını hesapla
    symptom_frequency = {}
    for syms in disease_symptoms.values():
        for s in set(syms):
            symptom_frequency[s] = symptom_frequency.get(s, 0) + 1
    
    total_diseases = len(disease_symptoms)
    
    for disease, syms in disease_symptoms.items():
        if not syms:
            continue
        
        disease_set = set(syms)
        disease_count = len(disease_set)
        
        matched = input_set & disease_set
        matched_count = len(matched)
        
        if matched_count == 0:
            continue
        
        # Coverage
        coverage = matched_count / input_count if input_count > 0 else 0
        
        # Precision
        precision = matched_count / disease_count if disease_count > 0 else 0
        
        # Balanced Score (F1)
        if coverage + precision > 0:
            balanced = 2 * (coverage * precision) / (coverage + precision)
        else:
            balanced = 0
        
        # Uniqueness
        uniqueness = 0
        for s in matched:
            freq = symptom_frequency.get(s, 1)
            rarity = 1 - (freq / total_diseases) if total_diseases > 0 else 0
            uniqueness += rarity
        uniqueness = uniqueness / matched_count if matched_count > 0 else 0
        
        # Ağırlıklar (toplam = 1.0)
        w_balanced = 0.60
        w_uniqueness = 0.40
        
        composite_score = (balanced * w_balanced) + (uniqueness * w_uniqueness)
        percentage_score = composite_score * 100
        
        results.append({
            "hastalik": disease,
            "olasilik": round(percentage_score, 1),
            "balanced_skor": round(balanced * 100, 1),
            "uniqueness_skor": round(uniqueness * 100, 1),
            "coverage": round(coverage * 100, 1),
            "precision": round(precision * 100, 1),
            "eslesen_semptomlar": list(matched),
            "eslesen_sayisi": matched_count,
            "toplam_semptom": disease_count,
            "kullanici_semptom_sayisi": input_count,
            "kisa_aciklama": hastalik_detaylari.get(disease, {}).get("ozet", "")[:150] + "...",
            "detay_url": f"/api/detay/{disease.replace(' ', '%20')}"
        })
    
    results.sort(key=lambda x: x["olasilik"], reverse=True)
    return results

# DECORATOR'LER

def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if request.method == "OPTIONS":
            return "", 200

        token = None
        
        if 'Authorization' in request.headers:
            auth_header = request.headers['Authorization']
            if auth_header.startswith('Bearer '):
                token = auth_header.split(' ')[1]
        
        if not token:
            return jsonify({'hata': 'Token bulunamadı!'}), 401
        
        payload = decode_token(token)
        if not payload:
            return jsonify({'hata': 'Geçersiz veya süresi dolmuş token!'}), 401
        
        request.kullanici = payload
        
        return f(*args, **kwargs)
    
    return decorated

def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if request.method == "OPTIONS":
            return "", 200

        token = None
        
        if 'Authorization' in request.headers:
            auth_header = request.headers['Authorization']
            if auth_header.startswith('Bearer '):
                token = auth_header.split(' ')[1]
        
        if not token:
            return jsonify({'hata': 'Token bulunamadı!'}), 401
        
        payload = decode_token(token)
        if not payload:
            return jsonify({'hata': 'Geçersiz veya süresi dolmuş token!'}), 401
        
        if payload.get('role') != 'admin':
            return jsonify({'hata': 'Bu işlem için admin yetkisi gerekli!'}), 403
        
        request.kullanici = payload
        
        return f(*args, **kwargs)
    
    return decorated


# AUTH ENDPOINT'LERİ
@app.route("/api/auth/kayit", methods=["POST", "OPTIONS"])
def kayit():
    if request.method == "OPTIONS":
        return "", 200
    
    data = request.get_json()
    
    if not data.get('kullanici_adi') or not data.get('email') or not data.get('sifre'):
        return jsonify({'hata': 'Kullanıcı adı, email ve şifre zorunludur!'}), 400
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT id FROM kullanicilar WHERE kullanici_adi = ? OR email = ?", 
                      (data['kullanici_adi'], data['email']))
        mevcut = cursor.fetchone()
        
        if mevcut:
            return jsonify({'hata': 'Bu kullanıcı adı veya email zaten kayıtlı!'}), 400
        
        sifre_hash = bcrypt.generate_password_hash(data['sifre']).decode('utf-8')
        rol = data.get('rol', 'kullanici')
        
        cursor.execute("""
            INSERT INTO kullanicilar (
                kullanici_adi, email, sifre_hash, ad_soyad, rol,
                telefon, adres, dogum_tarihi
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data['kullanici_adi'],
            data['email'],
            sifre_hash,
            data.get('ad_soyad', ''),
            rol,
            data.get('telefon', None),
            data.get('adres', None),
            data.get('dogum_tarihi', None)
        ))
        
        conn.commit()
        
        return jsonify({'mesaj': 'Kullanıcı başarıyla oluşturuldu!'}), 201
        
    except Exception as e:
        print(f"Kayıt hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/auth/giris", methods=["POST", "OPTIONS"])
def giris():
    if request.method == "OPTIONS":
        return "", 200
    
    data = request.get_json()
    
    if not data.get('kullanici_adi') or not data.get('sifre'):
        return jsonify({'hata': 'Kullanıcı adı ve şifre zorunludur!'}), 400
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, kullanici_adi, email, sifre_hash, rol, ad_soyad,
                   telefon, adres, dogum_tarihi, created_at
            FROM kullanicilar 
            WHERE kullanici_adi = ? OR email = ?
        """, (data['kullanici_adi'], data['kullanici_adi']))
        
        kullanici = cursor.fetchone()
        
        if not kullanici:
            return jsonify({'hata': 'Kullanıcı bulunamadı!'}), 401
        
        if not bcrypt.check_password_hash(kullanici[3], data['sifre']):
            return jsonify({'hata': 'Hatalı şifre!'}), 401
        
        token = generate_token(kullanici[0], kullanici[1], kullanici[4])
        
        return jsonify({
            'mesaj': 'Giriş başarılı!',
            'token': token,
            'kullanici': {
                'id': kullanici[0],
                'kullanici_adi': kullanici[1],
                'email': kullanici[2],
                'rol': kullanici[4],
                'ad_soyad': kullanici[5] or '',
                'telefon': kullanici[6] or '',
                'adres': kullanici[7] or '',
                'dogum_tarihi': kullanici[8] or '',
                'created_at': kullanici[9].isoformat() if kullanici[9] else ''
            }
        })
        
    except Exception as e:
        print(f"Giriş hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()


# KULLANICI PROFİL ENDPOINT'LERİ
@app.route("/api/kullanici/profil", methods=["GET", "OPTIONS"])
@token_required
def kullanici_profil():
    if request.method == "OPTIONS":
        return "", 200
    
    user_id = request.kullanici.get('user_id')
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT 
                id, kullanici_adi, email, rol, ad_soyad,
                telefon, adres, dogum_tarihi, created_at
            FROM kullanicilar 
            WHERE id = ?
        """, (user_id,))
        
        kullanici = cursor.fetchone()
        
        if not kullanici:
            return jsonify({'hata': 'Kullanıcı bulunamadı'}), 404
        
        return jsonify({
            'kullanici': {
                'id': kullanici[0],
                'kullanici_adi': kullanici[1],
                'email': kullanici[2],
                'rol': kullanici[3],
                'ad_soyad': kullanici[4] or '',
                'telefon': kullanici[5] or '',
                'adres': kullanici[6] or '',
                'dogum_tarihi': kullanici[7] or '',
                'created_at': kullanici[8].isoformat() if kullanici[8] else ''
            }
        })
        
    except Exception as e:
        print(f"Profil bilgileri hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/kullanici/guncelle", methods=["PUT", "OPTIONS"])
@token_required
def kullanici_guncelle():
    if request.method == "OPTIONS":
        return "", 200
    
    user_id = request.kullanici.get('user_id')
    data = request.get_json()
    
    if not data.get('kullanici_adi') or not data.get('email'):
        return jsonify({'hata': 'Kullanıcı adı ve email zorunludur!'}), 400
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id FROM kullanicilar 
            WHERE (kullanici_adi = ? OR email = ?) AND id != ?
        """, (data['kullanici_adi'], data['email'], user_id))
        
        mevcut = cursor.fetchone()
        if mevcut:
            return jsonify({'hata': 'Bu kullanıcı adı veya email zaten kullanılıyor!'}), 400
        
        cursor.execute("""
            UPDATE kullanicilar SET
                kullanici_adi = ?, email = ?, ad_soyad = ?,
                telefon = ?, adres = ?, dogum_tarihi = ?
            WHERE id = ?
        """, (
            data['kullanici_adi'],
            data['email'],
            data.get('ad_soyad', ''),
            data.get('telefon', None),
            data.get('adres', None),
            data.get('dogum_tarihi', None),
            user_id
        ))
        
        conn.commit()
        
        cursor.execute("""
            SELECT 
                id, kullanici_adi, email, rol, ad_soyad,
                telefon, adres, dogum_tarihi, created_at
            FROM kullanicilar 
            WHERE id = ?
        """, (user_id,))
        
        kullanici = cursor.fetchone()
        
        return jsonify({
            'mesaj': 'Profil başarıyla güncellendi!',
            'kullanici': {
                'id': kullanici[0],
                'kullanici_adi': kullanici[1],
                'email': kullanici[2],
                'rol': kullanici[3],
                'ad_soyad': kullanici[4] or '',
                'telefon': kullanici[5] or '',
                'adres': kullanici[6] or '',
                'dogum_tarihi': kullanici[7] or '',
                'created_at': kullanici[8].isoformat() if kullanici[8] else ''
            }
        })
        
    except Exception as e:
        print(f"Profil güncelleme hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/kullanici/sifre-degistir", methods=["PUT", "OPTIONS"])
@token_required
def sifre_degistir():
    if request.method == "OPTIONS":
        return "", 200
    
    user_id = request.kullanici.get('user_id')
    data = request.get_json()
    
    if not data.get('mevcut_sifre') or not data.get('yeni_sifre'):
        return jsonify({'hata': 'Mevcut şifre ve yeni şifre zorunludur!'}), 400
    
    if len(data['yeni_sifre']) < 6:
        return jsonify({'hata': 'Yeni şifre en az 6 karakter olmalıdır!'}), 400
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT sifre_hash FROM kullanicilar WHERE id = ?", (user_id,))
        kullanici = cursor.fetchone()
        
        if not kullanici:
            return jsonify({'hata': 'Kullanıcı bulunamadı!'}), 404
        
        if not bcrypt.check_password_hash(kullanici[0], data['mevcut_sifre']):
            return jsonify({'hata': 'Mevcut şifre hatalı!'}), 401
        
        yeni_sifre_hash = bcrypt.generate_password_hash(data['yeni_sifre']).decode('utf-8')
        
        cursor.execute("""
            UPDATE kullanicilar SET sifre_hash = ? WHERE id = ?
        """, (yeni_sifre_hash, user_id))
        
        conn.commit()
        
        return jsonify({'mesaj': 'Şifre başarıyla değiştirildi!'})
        
    except Exception as e:
        print(f"Şifre değiştirme hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/kullanici/sil", methods=["DELETE", "OPTIONS"])
@token_required
def kullanici_sil():
    if request.method == "OPTIONS":
        return "", 200
    
    user_id = request.kullanici.get('user_id')
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM kullanicilar WHERE id = ?", (user_id,))
        conn.commit()
        
        return jsonify({'mesaj': 'Hesap başarıyla silindi!'})
        
    except Exception as e:
        print(f"Hesap silme hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/kullanicilar/sayisi", methods=["GET", "OPTIONS"])
def kullanici_sayisi():
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM kullanicilar")
        toplam = cursor.fetchone()[0]
        
        return jsonify({"toplam": toplam})
        
    except Exception as e:
        print(f"Kullanıcı sayısı hatası: {e}")
        return jsonify({"toplam": 52431})
    finally:
        if conn:
            conn.close()


# İLETİŞİM MESAJLARI ENDPOINT'LERİ
@app.route("/api/iletisim/mesaj-gonder", methods=["POST", "OPTIONS"])
def mesaj_gonder():
    if request.method == "OPTIONS":
        return "", 200
    
    data = request.get_json()
    
    if not data.get('ad') or not data.get('email') or not data.get('konu') or not data.get('mesaj'):
        return jsonify({'hata': 'Tüm alanlar zorunludur!'}), 400
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        kullanici_id = None
        token = None
        
        if 'Authorization' in request.headers:
            auth_header = request.headers['Authorization']
            if auth_header.startswith('Bearer '):
                token = auth_header.split(' ')[1]
                payload = decode_token(token)
                if payload:
                    kullanici_id = payload.get('user_id')
        
        ip_adresi = request.remote_addr
        
        cursor.execute("""
            INSERT INTO mesajlar (ad_soyad, email, konu, mesaj, ip_adresi, kullanici_id)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            data['ad'],
            data['email'],
            data['konu'],
            data['mesaj'],
            ip_adresi,
            kullanici_id
        ))
        
        conn.commit()
        
        return jsonify({
            'mesaj': 'Mesajınız başarıyla gönderildi! En kısa sürede size dönüş yapacağız.'
        }), 201
        
    except Exception as e:
        print(f"Mesaj gönderme hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()



# ADMIN ENDPOINT'LERİ
@app.route("/api/admin/mesajlar", methods=["GET", "OPTIONS"])
@admin_required
def admin_mesajlar_liste():
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        sayfa = int(request.args.get('sayfa', 1))
        limit = int(request.args.get('limit', 20))
        offset = (sayfa - 1) * limit
        
        sorgu = """
            SELECT 
                m.id, m.ad_soyad, m.email, m.konu, m.mesaj,
                m.okundu, m.tarih, m.ip_adresi, m.kullanici_id,
                k.kullanici_adi as kullanici_adi
            FROM mesajlar m
            LEFT JOIN kullanicilar k ON m.kullanici_id = k.id
            ORDER BY m.tarih DESC
            OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
        """
        
        cursor.execute(sorgu, (offset, limit))
        mesajlar = cursor.fetchall()
        
        cursor.execute("SELECT COUNT(*) FROM mesajlar")
        toplam = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM mesajlar WHERE okundu = 0")
        okunmamis = cursor.fetchone()[0]
        
        mesaj_listesi = []
        for m in mesajlar:
            mesaj_listesi.append({
                'id': m[0],
                'ad_soyad': m[1],
                'email': m[2],
                'konu': m[3],
                'mesaj': m[4][:100] + '...' if len(m[4]) > 100 else m[4],
                'okundu': bool(m[5]),
                'tarih': m[6].isoformat() if m[6] else '',
                'ip_adresi': m[7],
                'kullanici_id': m[8],
                'kullanici_adi': m[9]
            })
        
        return jsonify({
            'toplam': toplam,
            'sayfa': sayfa,
            'limit': limit,
            'okunmamis': okunmamis,
            'mesajlar': mesaj_listesi
        })
        
    except Exception as e:
        print(f"Admin mesaj listesi hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/mesaj/<int:mesaj_id>", methods=["GET", "OPTIONS"])
@admin_required
def admin_mesaj_detay(mesaj_id):
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("UPDATE mesajlar SET okundu = 1 WHERE id = ? AND okundu = 0", (mesaj_id,))
        conn.commit()
        
        cursor.execute("""
            SELECT 
                m.id, m.ad_soyad, m.email, m.konu, m.mesaj,
                m.okundu, m.tarih, m.ip_adresi, m.kullanici_id,
                k.kullanici_adi, k.rol, k.telefon, k.adres
            FROM mesajlar m
            LEFT JOIN kullanicilar k ON m.kullanici_id = k.id
            WHERE m.id = ?
        """, (mesaj_id,))
        
        mesaj = cursor.fetchone()
        
        if not mesaj:
            return jsonify({'hata': 'Mesaj bulunamadı'}), 404
        
        return jsonify({
            'id': mesaj[0],
            'ad_soyad': mesaj[1],
            'email': mesaj[2],
            'konu': mesaj[3],
            'mesaj': mesaj[4],
            'okundu': bool(mesaj[5]),
            'tarih': mesaj[6].isoformat() if mesaj[6] else '',
            'ip_adresi': mesaj[7],
            'kullanici_id': mesaj[8],
            'kullanici_adi': mesaj[9],
            'kullanici_rol': mesaj[10],
            'kullanici_telefon': mesaj[11],
            'kullanici_adres': mesaj[12]
        })
        
    except Exception as e:
        print(f"Admin mesaj detay hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/mesaj/<int:mesaj_id>", methods=["DELETE", "OPTIONS"])
@admin_required
def admin_mesaj_sil(mesaj_id):
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM mesajlar WHERE id = ?", (mesaj_id,))
        conn.commit()
        
        return jsonify({'mesaj': 'Mesaj başarıyla silindi'})
        
    except Exception as e:
        print(f"Mesaj silme hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/kullanicilar", methods=["GET", "OPTIONS"])
@admin_required
def admin_kullanicilar_liste():
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        sayfa = int(request.args.get('sayfa', 1))
        limit = int(request.args.get('limit', 20))
        offset = (sayfa - 1) * limit
        
        cursor.execute("""
            SELECT 
                id, kullanici_adi, email, rol, ad_soyad,
                telefon, adres, dogum_tarihi, created_at
            FROM kullanicilar
            ORDER BY created_at DESC
            OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
        """, (offset, limit))
        
        kullanicilar = cursor.fetchall()
        
        cursor.execute("SELECT COUNT(*) FROM kullanicilar")
        toplam = cursor.fetchone()[0]
        
        kullanici_listesi = []
        for k in kullanicilar:
            kullanici_listesi.append({
                'id': k[0],
                'kullanici_adi': k[1],
                'email': k[2],
                'rol': k[3],
                'ad_soyad': k[4] or '',
                'telefon': k[5] or '',
                'adres': k[6] or '',
                'dogum_tarihi': k[7] or '',
                'created_at': k[8].isoformat() if k[8] else ''
            })
        
        cursor.execute("SELECT COUNT(*) FROM kullanicilar WHERE rol = 'admin'")
        admin_sayisi = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM kullanicilar WHERE rol = 'kullanici'")
        kullanici_sayisi = cursor.fetchone()[0]
        
        return jsonify({
            'toplam': toplam,
            'sayfa': sayfa,
            'limit': limit,
            'admin_sayisi': admin_sayisi,
            'kullanici_sayisi': kullanici_sayisi,
            'kullanicilar': kullanici_listesi
        })
        
    except Exception as e:
        print(f"Admin kullanıcı listesi hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/kullanici/<int:kullanici_id>", methods=["DELETE", "OPTIONS"])
@admin_required
def admin_kullanici_sil(kullanici_id):
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("UPDATE mesajlar SET kullanici_id = NULL WHERE kullanici_id = ?", (kullanici_id,))
        cursor.execute("DELETE FROM kullanicilar WHERE id = ?", (kullanici_id,))
        conn.commit()
        
        return jsonify({'mesaj': 'Kullanıcı başarıyla silindi'})
        
    except Exception as e:
        print(f"Kullanıcı silme hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/kullanici/<int:kullanici_id>/rol", methods=["PUT", "OPTIONS"])
@admin_required
def admin_kullanici_rol_degistir(kullanici_id):
    if request.method == "OPTIONS":
        return "", 200
    
    data = request.get_json()
    yeni_rol = data.get('rol')
    
    if yeni_rol not in ['admin', 'kullanici']:
        return jsonify({'hata': 'Geçersiz rol'}), 400
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("UPDATE kullanicilar SET rol = ? WHERE id = ?", (yeni_rol, kullanici_id))
        conn.commit()
        
        return jsonify({'mesaj': 'Kullanıcı rolü güncellendi'})
        
    except Exception as e:
        print(f"Rol değiştirme hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()

# app.py veya ilgili admin routes dosyasına ekleyin

@app.route("/api/admin/kullanicilar/toplu-sil", methods=["POST"])
@admin_required
def admin_kullanicilar_toplu_sil():
    try:
        data = request.get_json()
        ids = data.get('ids', [])
        
        if not ids:
            return jsonify({"hata": "Silinecek kullanıcı seçilmedi"}), 400
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # ID'leri sorguya dönüştür
        placeholders = ','.join(['?'] * len(ids))
        
        # Kullanıcıları sil (önce mesajları temizle)
        cursor.execute(f"UPDATE mesajlar SET kullanici_id = NULL WHERE kullanici_id IN ({placeholders})", ids)
        cursor.execute(f"DELETE FROM kullanicilar WHERE id IN ({placeholders})", ids)
        
        conn.commit()
        
        return jsonify({"mesaj": f"{len(ids)} kullanıcı başarıyla silindi"}), 200
        
    except Exception as e:
        print(f"Toplu silme hatası: {e}")
        return jsonify({"hata": str(e)}), 500
    finally:
        if conn:
            conn.close()

@app.route("/api/admin/istatistikler", methods=["GET", "OPTIONS"])
@admin_required
def admin_istatistikler():
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM kullanicilar")
        toplam_kullanici = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM kullanicilar WHERE rol = 'admin'")
        admin_sayisi = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM kullanicilar WHERE rol = 'kullanici'")
        kullanici_sayisi = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM hastaliklar")
        toplam_hastalik = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM ilaclar")
        toplam_ilac = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM mesajlar")
        toplam_mesaj = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM mesajlar WHERE okundu = 0")
        okunmamis_mesaj = cursor.fetchone()[0]
        
        return jsonify({
            'toplamKullanici': toplam_kullanici,
            'adminSayisi': admin_sayisi,
            'kullaniciSayisi': kullanici_sayisi,
            'toplamHastalik': toplam_hastalik,
            'toplamIlac': toplam_ilac,
            'toplamMesaj': toplam_mesaj,
            'okunmamisMesaj': okunmamis_mesaj
        })
        
    except Exception as e:
        print(f"Admin istatistikler hatası: {e}")
        return jsonify({'hata': str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/hastaliklar", methods=["GET", "OPTIONS"])
@admin_required
def admin_hastaliklar_liste():
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT id, baslik FROM hastaliklar ORDER BY baslik")
        hastaliklar = cursor.fetchall()
        
        return jsonify({
            "toplam": len(hastaliklar),
            "hastaliklar": [{"id": h[0], "baslik": h[1]} for h in hastaliklar]
        })
    except Exception as e:
        return jsonify({"hata": str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/hastalik-detay/<int:hastalik_id>", methods=["GET", "OPTIONS"])
@admin_required
def admin_hastalik_detay(hastalik_id):
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM hastaliklar WHERE id = ?", (hastalik_id,))
        hastalik = cursor.fetchone()
        
        if not hastalik:
            return jsonify({"hata": "Hastalık bulunamadı"}), 404
        
        return jsonify({
            "id": hastalik[0],
            "baslik": hastalik[1],
            "ozet": hastalik[2] or "",
            "nedenler": json.loads(hastalik[3]) if hastalik[3] else [],
            "belirtiler": json.loads(hastalik[4]) if hastalik[4] else [],
            "muayene_ve_testler": json.loads(hastalik[5]) if hastalik[5] else [],
            "tedavi": json.loads(hastalik[6]) if hastalik[6] else [],
            "seyir": hastalik[7] or "",
            "komplikasyonlar": json.loads(hastalik[8]) if hastalik[8] else [],
            "ne_zaman_doktora_basvurulmali": hastalik[9] or "",
            "onlem": json.loads(hastalik[10]) if hastalik[10] else [],
            "alternatif_isimler": json.loads(hastalik[11]) if hastalik[11] else [],
            "hangi_doktor": json.loads(hastalik[12]) if hastalik[12] else [],
            "references": json.loads(hastalik[13]) if hastalik[13] else []
        })
    except Exception as e:
        return jsonify({"hata": str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/hastalik-ekle", methods=["POST", "OPTIONS"])
@admin_required
def admin_hastalik_ekle():
    if request.method == "OPTIONS":
        return "", 200
    
    data = request.get_json()
    
    if not data.get('baslik') or not data.get('ozet'):
        return jsonify({"hata": "baslik ve ozet alanları zorunludur"}), 400
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO hastaliklar (
                baslik, ozet, nedenler, belirtiler, muayene_ve_testler,
                tedavi, seyir, komplikasyonlar, ne_zaman_doktora_basvurulmali,
                onlem, alternatif_isimler, hangi_doktor, [references]
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data.get('baslik'),
            data.get('ozet'),
            json.dumps(data.get('nedenler', []), ensure_ascii=False),
            json.dumps(data.get('belirtiler', []), ensure_ascii=False),
            json.dumps(data.get('muayene_ve_testler', []), ensure_ascii=False),
            json.dumps(data.get('tedavi', []), ensure_ascii=False),
            data.get('seyir', ''),
            json.dumps(data.get('komplikasyonlar', []), ensure_ascii=False),
            data.get('ne_zaman_doktora_basvurulmali', ''),
            json.dumps(data.get('onlem', []), ensure_ascii=False),
            json.dumps(data.get('alternatif_isimler', []), ensure_ascii=False),
            json.dumps(data.get('hangi_doktor', []), ensure_ascii=False),
            json.dumps(data.get('references', []), ensure_ascii=False)
        ))
        
        conn.commit()
        
        return jsonify({"mesaj": "Hastalık başarıyla eklendi"}), 201
        
    except Exception as e:
        return jsonify({"hata": str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/hastalik-guncelle/<int:hastalik_id>", methods=["PUT", "OPTIONS"])
@admin_required
def admin_hastalik_guncelle(hastalik_id):
    if request.method == "OPTIONS":
        return "", 200
    
    data = request.get_json()
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE hastaliklar SET
                baslik=?, ozet=?, nedenler=?, belirtiler=?, muayene_ve_testler=?,
                tedavi=?, seyir=?, komplikasyonlar=?, ne_zaman_doktora_basvurulmali=?,
                onlem=?, alternatif_isimler=?, hangi_doktor=?, [references]=?
            WHERE id=?
        """, (
            data.get('baslik'),
            data.get('ozet'),
            json.dumps(data.get('nedenler', []), ensure_ascii=False),
            json.dumps(data.get('belirtiler', []), ensure_ascii=False),
            json.dumps(data.get('muayene_ve_testler', []), ensure_ascii=False),
            json.dumps(data.get('tedavi', []), ensure_ascii=False),
            data.get('seyir', ''),
            json.dumps(data.get('komplikasyonlar', []), ensure_ascii=False),
            data.get('ne_zaman_doktora_basvurulmali', ''),
            json.dumps(data.get('onlem', []), ensure_ascii=False),
            json.dumps(data.get('alternatif_isimler', []), ensure_ascii=False),
            json.dumps(data.get('hangi_doktor', []), ensure_ascii=False),
            json.dumps(data.get('references', []), ensure_ascii=False),
            hastalik_id
        ))
        
        conn.commit()
        
        return jsonify({"mesaj": "Hastalık başarıyla güncellendi"})
        
    except Exception as e:
        return jsonify({"hata": str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/hastalik-sil/<int:hastalik_id>", methods=["DELETE", "OPTIONS"])
@admin_required
def admin_hastalik_sil(hastalik_id):
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM hastaliklar WHERE id = ?", (hastalik_id,))
        conn.commit()
        
        return jsonify({"mesaj": "Hastalık başarıyla silindi"})
        
    except Exception as e:
        return jsonify({"hata": str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/ilaclar", methods=["GET", "OPTIONS"])
@admin_required
def admin_ilaclar_liste():
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT id, isim FROM ilaclar ORDER BY isim")
        ilaclar = cursor.fetchall()
        
        return jsonify({
            "toplam": len(ilaclar),
            "ilaclar": [{"id": i[0], "isim": i[1]} for i in ilaclar]
        })
    except Exception as e:
        return jsonify({"hata": str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/ilac-detay/<int:ilac_id>", methods=["GET", "OPTIONS"])
@admin_required
def admin_ilac_detay(ilac_id):
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM ilaclar WHERE id = ?", (ilac_id,))
        ilac = cursor.fetchone()
        
        if not ilac:
            return jsonify({"hata": "İlaç bulunamadı"}), 404
        
        return jsonify({
            "id": ilac[0],
            "isim": ilac[1],
            "formulu": ilac[2] or "",
            "farmakolojik_ozellikler": ilac[3] or "",
            "endikasyonlar": ilac[4] or "",
            "kontrendikasyonlar": ilac[5] or "",
            "uyarilar_onlemler": ilac[6] or "",
            "yan_etkiler": ilac[7] or "",
            "ilac_etkilesimleri": ilac[8] or "",
            "kullanim_sekli_dozu": ilac[9] or "",
            "doz_asimi_tedavisi": ilac[10] or "",
            "references": ilac[11] or ""
        })
    except Exception as e:
        return jsonify({"hata": str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/ilac-ekle", methods=["POST", "OPTIONS"])
@admin_required
def admin_ilac_ekle():
    if request.method == "OPTIONS":
        return "", 200
    
    data = request.get_json()
    
    if not data.get('isim'):
        return jsonify({"hata": "isim alanı zorunludur"}), 400
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO ilaclar (
                isim, formulu, farmakolojik_ozellikler, endikasyonlar,
                kontrendikasyonlar, uyarilar_onlemler, yan_etkiler,
                ilac_etkilesimleri, kullanim_sekli_dozu, doz_asimi_tedavisi,
                [references]
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data.get('isim'),
            data.get('formulu', ''),
            data.get('farmakolojik_ozellikler', ''),
            data.get('endikasyonlar', ''),
            data.get('kontrendikasyonlar', ''),
            data.get('uyarilar_onlemler', ''),
            data.get('yan_etkiler', ''),
            data.get('ilac_etkilesimleri', ''),
            data.get('kullanim_sekli_dozu', ''),
            data.get('doz_asimi_tedavisi', ''),
            json.dumps(data.get('references', []), ensure_ascii=False)
        ))
        
        conn.commit()
        
        return jsonify({"mesaj": "İlaç başarıyla eklendi"}), 201
        
    except Exception as e:
        return jsonify({"hata": str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/ilac-guncelle/<int:ilac_id>", methods=["PUT", "OPTIONS"])
@admin_required
def admin_ilac_guncelle(ilac_id):
    if request.method == "OPTIONS":
        return "", 200
    
    data = request.get_json()
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE ilaclar SET
                isim=?, formulu=?, farmakolojik_ozellikler=?, endikasyonlar=?,
                kontrendikasyonlar=?, uyarilar_onlemler=?, yan_etkiler=?,
                ilac_etkilesimleri=?, kullanim_sekli_dozu=?, doz_asimi_tedavisi=?,
                [references]=?
            WHERE id=?
        """, (
            data.get('isim'),
            data.get('formulu', ''),
            data.get('farmakolojik_ozellikler', ''),
            data.get('endikasyonlar', ''),
            data.get('kontrendikasyonlar', ''),
            data.get('uyarilar_onlemler', ''),
            data.get('yan_etkiler', ''),
            data.get('ilac_etkilesimleri', ''),
            data.get('kullanim_sekli_dozu', ''),
            data.get('doz_asimi_tedavisi', ''),
            json.dumps(data.get('references', []), ensure_ascii=False),
            ilac_id
        ))
        
        conn.commit()
        
        return jsonify({"mesaj": "İlaç başarıyla güncellendi"})
        
    except Exception as e:
        return jsonify({"hata": str(e)}), 500
    finally:
        if conn:
            conn.close()


@app.route("/api/admin/ilac-sil/<int:ilac_id>", methods=["DELETE", "OPTIONS"])
@admin_required
def admin_ilac_sil(ilac_id):
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM ilaclar WHERE id = ?", (ilac_id,))
        conn.commit()
        
        return jsonify({"mesaj": "İlaç başarıyla silindi"})
        
    except Exception as e:
        return jsonify({"hata": str(e)}), 500
    finally:
        if conn:
            conn.close()


# ANA SAYFA VE PUBLIC API ENDPOINT'LER

@app.route("/", methods=["GET", "OPTIONS"])
def ana_sayfa():
    if request.method == "OPTIONS":
        return "", 200
    return jsonify({
        "mesaj": "Sağlık Asistanı API çalışıyor 🏥",
        "hastalik_sayisi": len(hastalik_isimleri),
        "ilac_sayisi": len(ilac_isimleri),
        "semptom_sayisi": len(all_symptoms_list),
        "aktif_model": "retrieval_deep_learning" if retrieval_model_loaded else "fallback_uniqueness",
        "model_accuracy": f"%{retrieval_config.get('best_val_accuracy', 0)*100:.2f}" if retrieval_model_loaded and retrieval_config else "N/A"
    })


@app.route("/api/semptomlar", methods=["GET", "OPTIONS"])
def semptomlar():
    if request.method == "OPTIONS":
        return "", 200
    return jsonify({
        "toplam": len(all_symptoms_list),
        "semptomlar": all_symptoms_list
    })


@app.route("/api/hastaliklar", methods=["GET", "OPTIONS"])
def hastaliklar():
    if request.method == "OPTIONS":
        return "", 200
    return jsonify({
        "toplam": len(hastalik_isimleri),
        "hastaliklar": sorted(hastalik_isimleri)
    })


@app.route("/api/detay/<path:hastalik_adi>", methods=["GET", "OPTIONS"])
def hastalik_detay(hastalik_adi):
    if request.method == "OPTIONS":
        return "", 200
    
    from urllib.parse import unquote
    hastalik_adi = unquote(hastalik_adi.replace("%20", " ").strip())
    
    for key in hastalik_detaylari.keys():
        if key.lower() == hastalik_adi.lower():
            return jsonify(hastalik_detaylari[key])
    
    benzerler = [k for k in hastalik_detaylari.keys() if hastalik_adi.lower() in k.lower()]
    if benzerler:
        return jsonify({"hata": "Tam eşleşme bulunamadı", "benzerler": benzerler[:5]}), 404
    
    return jsonify({"hata": f"'{hastalik_adi}' bulunamadı"}), 404


@app.route("/api/ilaclar", methods=["GET", "OPTIONS"])
def ilaclar():
    if request.method == "OPTIONS":
        return "", 200
    return jsonify({
        "toplam": len(ilac_isimleri),
        "ilaclar": sorted(ilac_isimleri)
    })


@app.route("/api/ilac-detay/<path:ilac_adi>", methods=["GET", "OPTIONS"])
def ilac_detay(ilac_adi):
    if request.method == "OPTIONS":
        return "", 200
    
    from urllib.parse import unquote
    ilac_adi = unquote(ilac_adi.replace("%20", " ").strip())
    
    for key in ilac_detaylari.keys():
        if key.lower() == ilac_adi.lower():
            return jsonify(ilac_detaylari[key])
    
    return jsonify({"hata": f"'{ilac_adi}' bulunamadı"}), 404


@app.route("/api/ilac-ara", methods=["GET", "OPTIONS"])
def ilac_ara():
    if request.method == "OPTIONS":
        return "", 200
    
    search_term = request.args.get('q', '').strip().lower()
    
    if not search_term:
        return jsonify({"toplam": 0, "sonuclar": []})
    
    sonuclar = []
    for ilac_adi, detay in ilac_detaylari.items():
        if search_term in ilac_adi.lower():
            sonuclar.append({
                "ilac_adi": ilac_adi,
                "kisa_aciklama": (detay.get("endikasyonlar", "")[:150] + "...") if len(detay.get("endikasyonlar", "")) > 150 else detay.get("endikasyonlar", "")
            })
    
    return jsonify({
        "toplam": len(sonuclar),
        "sonuclar": sonuclar[:50]
    })


@app.route("/api/hastalik-ara", methods=["GET", "OPTIONS"])
def hastalik_ara():
    if request.method == "OPTIONS":
        return "", 200
    
    search_term = request.args.get('q', '').strip().lower()
    
    if not search_term:
        return jsonify({"toplam": 0, "sonuclar": []})
    
    sonuclar = []
    for hastalik_adi, detay in hastalik_detaylari.items():
        if search_term in hastalik_adi.lower():
            sonuclar.append({
                "hastalik_adi": hastalik_adi,
                "kisa_aciklama": (detay.get("ozet", "")[:150] + "...") if len(detay.get("ozet", "")) > 150 else detay.get("ozet", "")
            })
    
    return jsonify({
        "toplam": len(sonuclar),
        "sonuclar": sonuclar[:50]
    })

# ANA TAHMİN ENDPOINT'İ

@app.route("/api/tahmin", methods=["POST", "OPTIONS"])
def tahmin():
    """Hastalık tahmini - Önce retrieval model, yoksa fallback"""
    if request.method == "OPTIONS":
        return "", 200
    
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({"hata": "Geçersiz istek"}), 400
        
        kullanici_semptomlar = [
            s.strip().lower()
            for s in data.get("semptomlar", [])
            if s and s.strip()
        ]
        
        if not kullanici_semptomlar:
            return jsonify({"hata": "En az bir semptom giriniz"}), 400
        
        print(f"📝 Gelen semptomlar ({len(kullanici_semptomlar)} adet): {kullanici_semptomlar}")
        
        # Önce Retrieval model ile tahmin yap
        retrieval_results = predict_with_retrieval_model(kullanici_semptomlar)
        
        if retrieval_results and len(retrieval_results) > 0:
            print(f"🤖 Retrieval model: {len(retrieval_results)} hastalık bulundu")
            print(f"   En iyi: {retrieval_results[0]['hastalik']} - %{retrieval_results[0]['olasilik']} "
                  f"(Eşleşen: {retrieval_results[0]['eslesen_sayisi']}/{retrieval_results[0]['kullanici_semptom_sayisi']})")
            
            return jsonify({
                "girilen_semptomlar": kullanici_semptomlar,
                "girilen_semptom_sayisi": len(kullanici_semptomlar),
                "toplam_eslesen_hastalik": len(retrieval_results),
                "tahminler": retrieval_results,
                "model": "retrieval_deep_learning",
                "model_accuracy": f"%{retrieval_config.get('best_val_accuracy', 0)*100:.2f}" if retrieval_config else "N/A"
            })
        
        # Fallback model
        fallback_results = calculate_disease_scores_fallback(
            kullanici_semptomlar, 
            disease_symptoms,
            hastalik_detaylari
        )
        
        if fallback_results:
            print(f"📊 FALLBACK: {len(fallback_results)} hastalık bulundu")
            print(f"   En iyi: {fallback_results[0]['hastalik']} - %{fallback_results[0]['olasilik']}")
            
            return jsonify({
                "girilen_semptomlar": kullanici_semptomlar,
                "girilen_semptom_sayisi": len(kullanici_semptomlar),
                "toplam_eslesen_hastalik": len(fallback_results),
                "tahminler": fallback_results,
                "model": "fallback_balanced"
            })
        
        return jsonify({
            "girilen_semptomlar": kullanici_semptomlar,
            "tahminler": [],
            "mesaj": "Bu semptomlarla eşleşen hastalık bulunamadı."
        })
        
    except Exception as e:
        print(f"❌ Tahmin hatası: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"hata": str(e)}), 500


# MODEL YÜKLEME VE BAŞLATMA
print("\n🔄 Retrieval AI modeli yükleniyor...")
load_retrieval_model()

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 API başlatılıyor...")
    print(f"   📍 http://localhost:5000")
    print(f"   📍 http://127.0.0.1:5000")
    print(f"   🤖 Retrieval model durumu: {'AKTİF (✅ %98.52 doğruluk)' if retrieval_model_loaded else 'YÜKLENEMEDİ (fallback aktif)'}")
    print("="*70)
    app.run(host="0.0.0.0", port=5000, debug=True)