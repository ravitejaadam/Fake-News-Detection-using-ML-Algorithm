import re
import pickle
import os
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Preprocessing function exactly as defined
def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Load models
models = {}
def load_models():
    try:
        # Check both root and models/ directory as confirmed by user
        paths_to_check = ['./', 'models/']
        tfidf_path = None
        svm_path = None
        lr_path = None

        for p in paths_to_check:
            t = os.path.join(p, 'tfidf.pkl')
            s = os.path.join(p, 'svm_model.pkl')
            l = os.path.join(p, 'lr_model.pkl')
            if os.path.exists(t) and os.path.exists(s) and os.path.exists(l):
                tfidf_path, svm_path, lr_path = t, s, l
                break
        
        if not tfidf_path:
            # Fallback to checking individually in root
            if os.path.exists('tfidf.pkl') and os.path.exists('svm_model.pkl') and os.path.exists('lr_model.pkl'):
                tfidf_path, svm_path, lr_path = 'tfidf.pkl', 'svm_model.pkl', 'lr_model.pkl'
            else:
                raise FileNotFoundError("Model files (tfidf.pkl, svm_model.pkl, lr_model.pkl) not found in root or models/ directory.")

        with open(tfidf_path, 'rb') as f:
            models['tfidf'] = pickle.load(f)
        with open(svm_path, 'rb') as f:
            models['svm'] = pickle.load(f)
        with open(lr_path, 'rb') as f:
            models['lr'] = pickle.load(f)
            
        # Print classes for verification
        for name in ['lr', 'svm']:
            if hasattr(models[name], 'classes_'):
                print(f"{name.upper()} Classes: {models[name].classes_}")
            else:
                print(f"{name.upper()} has no classes_ attribute.")
                
        print(f"Models loaded successfully from {os.path.abspath(os.path.dirname(tfidf_path))}.")
    except Exception as e:
        print(f"CRITICAL ERROR: Could not load models. {e}")
        return False
    return True

# Initial load
if not load_models():
    print("Warning: Application starting without models loaded.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not models:
        if not load_models():
            return jsonify({"error": "Models not loaded on server."}), 500

    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "No text provided"}), 400
    
    input_text = data['text'].strip()
    if not input_text:
        return jsonify({"error": "Empty text provided"}), 400

    try:
        # 1. Clean text
        cleaned = clean_text(input_text)
        
        # 2. Transform using TF-IDF
        vectorized = models['tfidf'].transform([cleaned])
        
        # 3. Predict using both models
        # Model outputs 0 or 1. Mapping: 1 -> REAL, 0 -> FAKE
        lr_pred = models['lr'].predict(vectorized)[0]
        svm_pred = models['svm'].predict(vectorized)[0]
        
        # Explicit mapping for 0/1 predictions
        # Change these values if your model uses a different mapping
        LABEL_MAP = {
            0: "FAKE",
            1: "REAL"
        }

        def map_label(model_name, pred):
            model = models[model_name]
            
            # 1. Check if model has string classes (e.g., ['FAKE', 'REAL'])
            if hasattr(model, 'classes_'):
                classes = model.classes_
                try:
                    # If pred is numeric index
                    idx = int(pred)
                    if 0 <= idx < len(classes):
                        label = str(classes[idx]).upper()
                        # If the class itself is '0' or '1', fall through to LABEL_MAP
                        if label not in ['0', '1']:
                            return label
                except:
                    pass
                
                # If pred is already one of the classes and it's a string
                if isinstance(pred, str) and pred in classes:
                    return pred.upper()

            # 2. Use the LABEL_MAP for numeric 0/1 predictions
            try:
                p_val = int(pred)
                return LABEL_MAP.get(p_val, str(pred).upper())
            except:
                return str(pred).upper()

        lr_result = map_label('lr', lr_pred)
        svm_result = map_label('svm', svm_pred)
        
        # 4. Decision Rule
        # If both models give SAME prediction: Final output = that prediction
        # If models give DIFFERENT predictions: Final output = SVM prediction
        if lr_result == svm_result:
            final_result = lr_result
        else:
            final_result = svm_result
            
        return jsonify({
            "logistic_regression": lr_result,
            "svm": svm_result,
            "final_prediction": final_result
        })
        
    except Exception as e:
        return jsonify({"error": f"Prediction error: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
