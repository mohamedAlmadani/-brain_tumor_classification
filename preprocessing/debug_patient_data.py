import pickle

with open('data/processed/patient_data.pkl', 'rb') as f:
    data = pickle.load(f)

print("📊 Type of data:", type(data))
if isinstance(data, list):
    print("📏 Length of list:", len(data))
    print("🧪 First item type:", type(data[0]))
    print("🔍 First item content:", data[0])
elif isinstance(data, dict):
    print("🧪 First few keys:", list(data.keys())[:5])
    print("🔍 First item content:", list(data.items())[0])
else:
    print("❓ Unknown data format")
