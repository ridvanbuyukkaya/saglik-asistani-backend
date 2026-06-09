# Python konsolunda çalıştırın
import pyodbc
import json

conn = pyodbc.connect(
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=localhost;"
    "DATABASE=SaglikDB;"
    "Trusted_Connection=yes;"
)

cursor = conn.cursor()

# Mpox için doğru belirtiler (Maymun Çiçeği)
mpox_belirtiler = [
    "ateş",
    "baş ağrısı",
    "kas ağrısı",
    "sırt ağrısı",
    "lenf bezlerinde şişlik",
    "titreme",
    "yorgunluk",
    "cilt döküntüsü",
    "su çiçeği benzeri döküntü",
    "yüzde başlayan döküntü",
    "ellerde ve ayaklarda döküntü",
    "ağız içinde yaralar",
    "kaşıntı"
]

# Grip için belirtileri de kontrol et (gerekirse ekle)
grip_belirtiler = [
    "ateş",
    "öksürük",
    "baş ağrısı",
    "halsizlik",
    "kas ağrısı",
    "yorgunluk",
    "boğaz ağrısı",
    "burun akıntısı",
    "titreme",
    "iştahsızlık",
    "burun tıkanıklığı",
    "hapşırık"
]

# Mpox'u güncelle
mpox_json = json.dumps(mpox_belirtiler, ensure_ascii=False)
cursor.execute("""
    UPDATE hastaliklar 
    SET belirtiler = ? 
    WHERE id = 868
""", (mpox_json,))

# Grip'i güncelle (isteğe bağlı)
grip_json = json.dumps(grip_belirtiler, ensure_ascii=False)
cursor.execute("""
    UPDATE hastaliklar 
    SET belirtiler = ? 
    WHERE id = 1445
""", (grip_json,))

conn.commit()

print(f"✅ Mpox güncellendi: {len(mpox_belirtiler)} belirti")
print(f"✅ Grip güncellendi: {len(grip_belirtiler)} belirti")

# Kontrol et
cursor.execute("SELECT id, baslik, belirtiler FROM hastaliklar WHERE id IN (868, 1445)")
for row in cursor.fetchall():
    print(f"\n{row[1]} (ID: {row[0]}):")
    belirtiler = json.loads(row[2])
    print(f"   {len(belirtiler)} belirti: {', '.join(belirtiler[:8])}...")

cursor.close()
conn.close()