# model_loader.py
import numpy as np
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from typing import List, Dict, Tuple, Set
import re

# Semptom eş anlamlılık sözlüğü
SYMPTOM_SYNONYMS = {
    "ateş": ["ateş", "yüksek ateş", "humma", "sıcak basması", "ateşi yüksek", "ateşlenme"],
    "öksürük": ["öksürük", "kuru öksürük", "balgamlı öksürük", "kesik kesik öksürük", "öksürme"],
    "baş ağrısı": ["baş ağrısı", "şiddetli baş ağrısı", "baş ağrıları", "migren", "başım ağrıyor"],
    "halsizlik": ["halsizlik", "yorgunluk", "bitkinlik", "aşırı yorgunluk", "enerji düşüklüğü", "letarji", "güçsüzlük", "dermansızlık"],
    "kas ağrısı": ["kas ağrısı", "eklem ağrısı", "miyalji", "vücut ağrısı", "yaygın kas ve eklem ağrıları"],
    "yorgunluk": ["yorgunluk", "halsizlik", "bitkinlik", "aşırı yorgunluk", "enerji düşüklüğü", "uyku hali"],
    "morarma": ["morarma", "ekimoz", "cilt altı kanama", "çürük"],
    "nefes darlığı": ["nefes darlığı", "solunum zorluğu", "dispne", "hırıltılı solunum"],
    "kilo kaybı": ["kilo kaybı", "zayıflama", "istemsiz kilo kaybı"],
    "kemik ağrısı": ["kemik ağrısı", "kemiklerde ağrı", "kemik hassasiyeti"],
    "bulantı": ["bulantı", "mide bulantısı", "kusma hissi"],
    "kusma": ["kusma", "kusturma", "istifra"],
    "ishal": ["ishal", "diyare", "sulu dışkı", "sık tuvalet"],
    "karın ağrısı": ["karın ağrısı", "mide ağrısı", "karın bölgesinde ağrı", "kramp"],
    "mide yanması": ["mide yanması", "reflü", "göğüste yanma", "asit reflü"],
    "iştahsızlık": ["iştahsızlık", "anoreksi", "yemek yememe"],
    "cilt döküntüsü": ["cilt döküntüsü", "döküntü", "deri lezyonu", "kızarıklık"],
    "boğaz ağrısı": ["boğaz ağrısı", "farenjit", "boğaz yanması", "yutkunma zorluğu"],
    "burun akıntısı": ["burun akıntısı", "rinore", "burun akması"],
    "titreme": ["titreme", "üşüme", "titremeler", "soğuk terleme"]
}

def expand_symptoms(symptoms: List[str]) -> Set[str]:
    """Semptomları eş anlamlılarıyla genişletir"""
    expanded = set()
    for s in symptoms:
        s_lower = s.lower().strip()
        expanded.add(s_lower)
        for key, synonyms in SYMPTOM_SYNONYMS.items():
            if s_lower == key or s_lower in synonyms:
                expanded.update(synonyms)
                break
    return expanded


class TFIDFSimilarity:
    """TF-IDF vektörleri ile benzerlik hesaplar"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), max_features=5000)
        self.disease_vectors = None
        self.disease_names = None
    
    def fit(self, diseases: List[Dict]):
        """Modeli eğit"""
        self.disease_names = [d["name"] for d in diseases]
        symptom_texts = [" ".join(d["symptoms"]) for d in diseases]
        self.disease_vectors = self.vectorizer.fit_transform(symptom_texts)
        self.disease_vectors = normalize(self.disease_vectors, norm='l2')
    
    def predict(self, input_symptoms: List[str]) -> List[Tuple[int, float]]:
        """Tahmin yap"""
        input_text = " ".join(input_symptoms)
        input_vector = self.vectorizer.transform([input_text])
        input_vector = normalize(input_vector, norm='l2')
        similarities = cosine_similarity(input_vector, self.disease_vectors)[0]
        results = [(i, sim) for i, sim in enumerate(similarities) if sim > 0]
        results.sort(key=lambda x: x[1], reverse=True)
        return results


class JaccardSimilarity:
    """Jaccard benzerliği ile tahmin yapar"""
    
    def __init__(self):
        self.disease_sets = None
        self.disease_names = None
    
    def fit(self, diseases: List[Dict]):
        """Modeli eğit"""
        self.disease_names = [d["name"] for d in diseases]
        self.disease_sets = [set(d["symptoms"]) for d in diseases]
    
    def predict(self, input_symptoms: List[str]) -> List[Tuple[int, float]]:
        """Tahmin yap"""
        input_set = set(input_symptoms)
        results = []
        for i, disease_set in enumerate(self.disease_sets):
            if not disease_set:
                continue
            intersection = len(input_set & disease_set)
            union = len(input_set | disease_set)
            jaccard = intersection / union if union > 0 else 0
            ratio = intersection / len(disease_set) if disease_set else 0
            score = (jaccard * 0.7) + (ratio * 0.3)
            if score > 0:
                results.append((i, score))
        results.sort(key=lambda x: x[1], reverse=True)
        return results


class SemanticSimilarity:
    """Semantik benzerlik (basit kelime vektörleri ile)"""
    
    def __init__(self):
        self.word_vectors = {}
        self.disease_vectors = None
        self.disease_names = None
        self._build_pretrained_vectors()
    
    def _build_pretrained_vectors(self):
        """Basit semantik gruplar oluştur"""
        semantic_groups = {
            "enfeksiyon": ["ateş", "öksürük", "enfeksiyon", "mikrop", "bakteri", "virüs"],
            "solunum": ["nefes darlığı", "öksürük", "akciğer", "bronş", "pnömoni"],
            "sindirim": ["bulantı", "kusma", "ishal", "mide", "bağırsak", "karın ağrısı"],
            "kardiyovasküler": ["nefes darlığı", "göğüs ağrısı", "kalp", "damar", "tansiyon"],
            "nörolojik": ["baş ağrısı", "baş dönmesi", "sinir", "felç", "uyuşma"],
            "hematolojik": ["morarma", "kanama", "anemi", "lösemi", "kemik iliği"],
            "otoimmün": ["ateş", "yorgunluk", "eklem ağrısı", "bağışıklık", "inflamasyon"],
            "metabolik": ["kilo kaybı", "iştahsızlık", "yorgunluk", "diyabet", "şeker"],
            "onkoloji": ["kilo kaybı", "yorgunluk", "ateş", "morarma", "kanser", "tümör"],
            "dermatolojik": ["cilt döküntüsü", "kaşıntı", "kızarıklık", "deri", "egzama"]
        }
        for group, words in semantic_groups.items():
            vector = np.random.randn(100) * 0.01
            for word in words:
                self.word_vectors[word] = vector + np.random.randn(100) * 0.05
    
    def get_vector(self, text: str) -> np.ndarray:
        """Metin vektörünü hesapla"""
        words = text.lower().split()
        vectors = [self.word_vectors[w] for w in words if w in self.word_vectors]
        if not vectors:
            return np.zeros(100)
        return np.mean(vectors, axis=0)
    
    def fit(self, diseases: List[Dict]):
        """Modeli eğit"""
        self.disease_names = [d["name"] for d in diseases]
        self.disease_vectors = []
        for disease in diseases:
            text = " ".join(disease["symptoms"])
            vector = self.get_vector(text)
            self.disease_vectors.append(vector)
        self.disease_vectors = np.array(self.disease_vectors)
    
    def predict(self, input_symptoms: List[str]) -> List[Tuple[int, float]]:
        """Tahmin yap"""
        input_text = " ".join(input_symptoms)
        input_vector = self.get_vector(input_text)
        if np.all(input_vector == 0):
            return []
        similarities = []
        for i, vec in enumerate(self.disease_vectors):
            if np.all(vec == 0):
                sim = 0
            else:
                sim = np.dot(input_vector, vec) / (np.linalg.norm(input_vector) * np.linalg.norm(vec) + 1e-8)
            similarities.append((i, sim))
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:20]


class HierarchicalClassifier:
    """Hiyerarşik sınıflandırıcı - hastalık kategorilerini belirler"""
    
    CATEGORIES = {
        "enfeksiyon_hastaliklari": ["ateş", "öksürük", "enfeksiyon", "bakteri", "virüs", "mikrop", "iltihap"],
        "solunum_hastaliklari": ["nefes darlığı", "öksürük", "akciğer", "bronş", "pnömoni", "solunum"],
        "sindirim_hastaliklari": ["bulantı", "kusma", "ishal", "karın ağrısı", "mide", "reflü", "gastrit"],
        "kardiyovaskuler_hastaliklar": ["nefes darlığı", "göğüs ağrısı", "çarpıntı", "kalp", "tansiyon", "damar"],
        "norolojik_hastaliklar": ["baş ağrısı", "baş dönmesi", "uyuşma", "felç", "nöroloji", "sinir"],
        "hematolojik_hastaliklar": ["morarma", "kanama", "anemi", "yorgunluk", "lösemi", "kan"],
        "otoimmun_hastaliklar": ["ateş", "yorgunluk", "eklem ağrısı", "bağışıklık", "otoimmün"],
        "metabolik_hastaliklar": ["kilo kaybı", "iştahsızlık", "yorgunluk", "diyabet", "metabolizma"],
        "onkoloji": ["kilo kaybı", "yorgunluk", "ateş", "morarma", "kanser", "tümör", "malign"],
        "dermatolojik": ["cilt döküntüsü", "kaşıntı", "kızarıklık", "deri", "egzama", "döküntü"],
        "romatolojik": ["eklem ağrısı", "kas ağrısı", "şişlik", "romatizma", "artrit"]
    }
    
    def __init__(self):
        self.disease_categories = {}
    
    def fit(self, diseases: List[Dict]):
        """Hastalıkları kategorilere ayır"""
        for disease in diseases:
            symptoms_set = set(disease["symptoms"])
            best_category = "genel"
            best_score = 0
            for category, keywords in self.CATEGORIES.items():
                matches = len(symptoms_set & set(keywords))
                score = matches / len(keywords) if keywords else 0
                if score > best_score:
                    best_score = score
                    best_category = category
            self.disease_categories[disease["name"]] = best_category
    
    def predict(self, input_symptoms: List[str]) -> List[str]:
        """Girilen semptomlara göre olası kategorileri döndürür"""
        input_set = set(input_symptoms)
        category_scores = {}
        for category, keywords in self.CATEGORIES.items():
            matches = len(input_set & set(keywords))
            score = matches / len(keywords) if keywords else 0
            if score > 0:
                category_scores[category] = score
        sorted_categories = sorted(category_scores.items(), key=lambda x: x[1], reverse=True)
        return [cat for cat, score in sorted_categories[:3] if score > 0.1]


class HybridDiseasePredictor:
    """Tüm modelleri birleştiren hibrit tahmin sistemi"""
    
    def __init__(self):
        self.jaccard = JaccardSimilarity()
        self.tfidf = TFIDFSimilarity()
        self.semantic = SemanticSimilarity()
        self.hierarchical = HierarchicalClassifier()  # BU SATIRI EKLEYİN
        self.diseases = []
        self.all_symptoms = []
        self.weights = {
            "jaccard": 0.35,
            "tfidf": 0.25,
            "semantic": 0.25,
            "hierarchical": 0.15
        }
    
    def fit(self, diseases: List[Dict]):
        """Modeli eğit"""
        print("📊 Modeller eğitiliyor...")
        self.diseases = diseases
        
        all_symptoms_set = set()
        for d in diseases:
            all_symptoms_set.update(d["symptoms"])
        self.all_symptoms = sorted(list(all_symptoms_set))
        
        self.jaccard.fit(diseases)
        self.tfidf.fit(diseases)
        self.semantic.fit(diseases)
        self.hierarchical.fit(diseases)  # BU SATIRI EKLEYİN
        
        print("✅ Tüm modeller eğitildi")
    
    def predict(self, input_symptoms: List[str], top_n: int = 10) -> List[Dict]:
        """Tahmin yap"""
        expanded_symptoms = list(expand_symptoms(input_symptoms))
        
        jaccard_results = dict(self.jaccard.predict(expanded_symptoms))
        tfidf_results = dict(self.tfidf.predict(expanded_symptoms))
        semantic_results = dict(self.semantic.predict(expanded_symptoms))
        
        # hierarchical kontrolü ekleyin
        categories = []
        if hasattr(self, 'hierarchical') and self.hierarchical:
            try:
                categories = self.hierarchical.predict(expanded_symptoms)
            except Exception as e:
                print(f"Hiyerarşik sınıflandırma hatası: {e}")
        
        combined_scores = {}
        for i, disease in enumerate(self.diseases):
            score = 0
            if i in jaccard_results:
                score += jaccard_results[i] * self.weights["jaccard"]
            if i in tfidf_results:
                score += tfidf_results[i] * self.weights["tfidf"]
            if i in semantic_results:
                score += semantic_results[i] * self.weights["semantic"]
            
            # Hiyerarşik skor ekle (eğer varsa)
            if categories and hasattr(self, 'hierarchical') and self.hierarchical:
                disease_category = self.hierarchical.disease_categories.get(disease["name"], "genel")
                if disease_category in categories:
                    score += 0.1 * self.weights["hierarchical"]
            
            if score > 0:
                combined_scores[i] = score
        
        sorted_results = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        predictions = []
        for i, score in sorted_results:
            disease = self.diseases[i]
            input_set = set(expanded_symptoms)
            disease_set = set(disease["symptoms"])
            ortak = input_set & disease_set
            
            predictions.append({
                "hastalik_adi": disease["name"],
                "hastalik_id": disease["id"],
                "skor": round(score * 100, 1),
                "jaccard_skor": round(jaccard_results.get(i, 0) * 100, 1),
                "tfidf_skor": round(tfidf_results.get(i, 0) * 100, 1),
                "semantik_skor": round(semantic_results.get(i, 0) * 100, 1),
                "ortak_semptomlar": list(ortak),
                "ortak_sayisi": len(ortak),
                "toplam_semptom": len(disease_set),
                "ozet": disease.get("ozet", "")[:250],
                "onlem": disease.get("onlem", "")[:150] if isinstance(disease.get("onlem", ""), str) else str(disease.get("onlem", ""))[:150],
                "hangi_doktor": disease.get("hangi_doktor", [])
            })
        
        return predictions