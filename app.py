#!/usr/bin/env python3
"""
Baccarat Prediction API - Koyeb Optimized Version
Reduced memory usage and improved deployment compatibility
"""

import os
import json
import logging
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import tempfile
import gc

# Third-party libraries
import numpy as np
import joblib
from flask import Flask, request, jsonify, g
from flask_cors import CORS
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# CORS Configuration
CORS(app, 
     origins=[
         "https://cdpn.io",
         "https://codepen.io",
         "https://s.codepen.io",
         "http://localhost:*",
         "http://127.0.0.1:*",
         f"https://{os.environ.get('KOYEB_PUBLIC_DOMAIN', 'app')}.koyeb.app"
     ],
     methods=["GET", "POST", "DELETE", "OPTIONS"],
     allow_headers=["Content-Type", "Authorization"],
     supports_credentials=True)

# Reduced thread pool for lighter resource usage
executor = ThreadPoolExecutor(max_workers=1)

# Simplified Model Manager
class SimpleModelManager:
    def __init__(self):
        self._lock = threading.RLock()
        self.ml_model = None
        self.ml_label_encoder = None
        self.markov_chain_model = defaultdict(lambda: defaultdict(int))
        self.is_initialized = False
        self.is_training = False
        self.last_training_time = 0
        
        # Use temp directory for model files
        self.temp_dir = tempfile.gettempdir()
        self.MODEL_FILE = os.path.join(self.temp_dir, 'baccarat_model.joblib')
        self.ENCODER_FILE = os.path.join(self.temp_dir, 'encoder.joblib')
    
    def set_training_status(self, status):
        with self._lock:
            self.is_training = status
            if status:
                self.last_training_time = time.time()
    
    def get_training_status(self):
        with self._lock:
            return self.is_training
    
    def should_skip_training(self, min_interval=60):
        """Prevent frequent retraining"""
        with self._lock:
            return (time.time() - self.last_training_time) < min_interval

# Initialize model manager
model_manager = SimpleModelManager()

# Reduced constants for lower resource usage
LOOK_BACK = 5
MARKOV_LOOK_BACK = 2
MIN_TRAINING_DATA = 20
MAX_HISTORY_SIZE = 3000  # Reduced for memory efficiency

# Simplified Game History
class GameHistory:
    def __init__(self, max_size=MAX_HISTORY_SIZE):
        self._history = []
        self._lock = threading.RLock()
        self._max_size = max_size
    
    def get_history(self):
        with self._lock:
            return self._history.copy()
    
    def set_history(self, new_history):
        with self._lock:
            if len(new_history) > self._max_size:
                self._history = new_history[-self._max_size:]
                logger.warning(f"History truncated to {self._max_size} records")
            else:
                self._history = new_history.copy()
    
    def clear_history(self):
        with self._lock:
            self._history = []
    
    def size(self):
        with self._lock:
            return len(self._history)

game_history = GameHistory()

# Error handling decorator
def handle_errors(f):
    def decorated_function(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except ValueError as e:
            logger.warning(f"Validation error in {f.__name__}: {e}")
            return jsonify({"error": f"Invalid input: {str(e)}"}), 400
        except Exception as e:
            logger.error(f"Server error in {f.__name__}: {e}")
            return jsonify({"error": "Internal server error"}), 500
    decorated_function.__name__ = f.__name__
    return decorated_function

# Simplified Markov chain functions
def update_markov_chain(history_data):
    """Update Markov chain model"""
    with model_manager._lock:
        model_manager.markov_chain_model = defaultdict(lambda: defaultdict(int))
        
        if len(history_data) < MARKOV_LOOK_BACK + 1:
            return
        
        for i in range(len(history_data) - MARKOV_LOOK_BACK):
            current_state = tuple(history_data[i : i + MARKOV_LOOK_BACK])
            next_state = history_data[i + MARKOV_LOOK_BACK]
            model_manager.markov_chain_model[current_state][next_state] += 1

def predict_markov_chain(history_slice):
    """Markov chain prediction"""
    if len(history_slice) < MARKOV_LOOK_BACK:
        return {'B': 1/3, 'P': 1/3, 'T': 1/3}
    
    current_state = tuple(history_slice[-MARKOV_LOOK_BACK:])
    
    with model_manager._lock:
        if current_state not in model_manager.markov_chain_model:
            return {'B': 1/3, 'P': 1/3, 'T': 1/3}
        
        transitions = model_manager.markov_chain_model[current_state]
        total_transitions = sum(transitions.values())
        
        if total_transitions == 0:
            return {'B': 1/3, 'P': 1/3, 'T': 1/3}
        
        probabilities = {
            outcome: count / total_transitions
            for outcome, count in transitions.items()
        }
        
        for outcome in ['B', 'P', 'T']:
            if outcome not in probabilities:
                probabilities[outcome] = 0.0
        
        return probabilities

# Simplified feature engineering
def encode_result_for_ml(result):
    if result == 'B':
        return 0
    elif result == 'P':
        return 1
    elif result == 'T':
        return 2
    return 0

def get_simple_features(history_data):
    """Extract simple features for ML"""
    if len(history_data) < LOOK_BACK:
        return None
    
    features = []
    
    # Recent outcomes as numeric
    recent = history_data[-LOOK_BACK:]
    for result in recent:
        features.append(encode_result_for_ml(result))
    
    # Basic ratios
    total_len = len(history_data)
    features.append(history_data.count('B') / total_len)
    features.append(history_data.count('P') / total_len)
    features.append(history_data.count('T') / total_len)
    
    # Streak length
    if history_data:
        current = history_data[-1]
        streak = 1
        for i in range(2, min(len(history_data) + 1, 11)):  # Max streak of 10
            if history_data[-i] == current:
                streak += 1
            else:
                break
        features.append(streak)
    else:
        features.append(0)
    
    return np.array(features)

# Simplified model training
def prepare_training_data(history_data):
    """Prepare training data"""
    X_features = []
    y = []
    
    if len(history_data) < MIN_TRAINING_DATA:
        return np.array([]), np.array([])
    
    for i in range(LOOK_BACK, len(history_data)):
        context = history_data[:i]
        features = get_simple_features(context)
        
        if features is not None:
            X_features.append(features)
            y.append(encode_result_for_ml(history_data[i]))
    
    return np.array(X_features), np.array(y)

def train_simple_model(history_data):
    """Train a simple model"""
    X_features, y_labels = prepare_training_data(history_data)
    
    if len(X_features) == 0:
        return False, "No training data available"
    
    try:
        with model_manager._lock:
            # Use simple RandomForest for better compatibility
            model_manager.ml_model = RandomForestClassifier(
                n_estimators=30,
                max_depth=5,
                random_state=42,
                n_jobs=1  # Single thread for stability
            )
            
            model_manager.ml_model.fit(X_features, y_labels)
            
            # Initialize label encoder
            if model_manager.ml_label_encoder is None:
                model_manager.ml_label_encoder = LabelEncoder()
                model_manager.ml_label_encoder.fit(['B', 'P', 'T'])
            
            # Save models to temp directory
            try:
                joblib.dump(model_manager.ml_model, model_manager.MODEL_FILE)
                joblib.dump(model_manager.ml_label_encoder, model_manager.ENCODER_FILE)
                logger.info("Model saved successfully")
            except Exception as e:
                logger.warning(f"Could not save model: {e}")
            
            model_manager.is_initialized = True
            
            # Force garbage collection
            gc.collect()
            
            return True, "Model trained successfully"
            
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return False, f"Training failed: {str(e)}"

def load_simple_models():
    """Load existing models"""
    try:
        if os.path.exists(model_manager.MODEL_FILE):
            model_manager.ml_model = joblib.load(model_manager.MODEL_FILE)
            logger.info("Model loaded successfully")
        
        if os.path.exists(model_manager.ENCODER_FILE):
            model_manager.ml_label_encoder = joblib.load(model_manager.ENCODER_FILE)
        else:
            model_manager.ml_label_encoder = LabelEncoder()
            model_manager.ml_label_encoder.fit(['B', 'P', 'T'])
        
        model_manager.is_initialized = model_manager.ml_model is not None
        return model_manager.is_initialized
        
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        model_manager.ml_label_encoder = LabelEncoder()
        model_manager.ml_label_encoder.fit(['B', 'P', 'T'])
        return False

def predict_next_outcome(history_data):
    """Predict next outcome"""
    if not history_data:
        return {
            "prediction": "OBSERVE",
            "probabilities": {'B': 1/3, 'P': 1/3, 'T': 1/3},
            "confidence": 1/3,
            "source": "no_data"
        }
    
    results = {}
    
    # Markov prediction
    if len(history_data) >= MARKOV_LOOK_BACK:
        markov_probs = predict_markov_chain(history_data)
        markov_pred = max(markov_probs, key=markov_probs.get)
        results['markov'] = {
            "prediction": markov_pred,
            "probabilities": markov_probs,
            "confidence": markov_probs[markov_pred],
            "source": "markov"
        }
    
    # ML prediction
    if (model_manager.ml_model is not None and 
        len(history_data) >= MIN_TRAINING_DATA):
        try:
            features = get_simple_features(history_data)
            if features is not None:
                with model_manager._lock:
                    probas = model_manager.ml_model.predict_proba([features])[0]
                    pred_idx = np.argmax(probas)
                    
                    # Convert to outcome labels
                    outcome_map = {0: 'B', 1: 'P', 2: 'T'}
                    ml_pred = outcome_map[pred_idx]
                    
                    ml_prob_dict = {
                        outcome_map[i]: float(probas[i]) if i < len(probas) else 0.0
                        for i in range(3)
                    }
                    
                    results['ml'] = {
                        "prediction": ml_pred,
                        "probabilities": ml_prob_dict,
                        "confidence": float(probas[pred_idx]),
                        "source": "ml"
                    }
        except Exception as e:
            logger.error(f"ML prediction error: {e}")
    
    # Select best result
    if 'ml' in results and results['ml']['confidence'] > 0.4:
        return results['ml']
    elif 'markov' in results and results['markov']['confidence'] > 0.4:
        return results['markov']
    else:
        return {
            "prediction": "OBSERVE",
            "probabilities": {'B': 1/3, 'P': 1/3, 'T': 1/3},
            "confidence": 1/3,
            "source": "observe"
        }

# Input validation
def validate_history_data(data):
    """Validate history data"""
    if not isinstance(data, dict):
        raise ValueError("Data must be a JSON object")
    
    history = data.get('history', [])
    if not isinstance(history, list):
        raise ValueError("History must be an array")
    
    valid_outcomes = {'B', 'P', 'T'}
    validated_history = []
    
    for item in history:
        if not isinstance(item, str):
            raise ValueError(f"Invalid outcome type: {type(item)}")
        
        item_upper = item.upper()
        if item_upper not in valid_outcomes:
            raise ValueError(f"Invalid outcome: {item}")
        
        validated_history.append(item_upper)
    
    return validated_history

# Flask routes
@app.route('/')
@handle_errors
def home():
    """API homepage"""
    return jsonify({
        "message": "Baccarat Prediction API (Koyeb Optimized)",
        "status": "running",
        "version": "2.0"
    })

@app.route('/predict', methods=['POST'])
@handle_errors
def predict():
    """Predict next outcome"""
    data = request.get_json()
    if not data:
        return jsonify({"error": "Please provide JSON data"}), 400
    
    history = validate_history_data(data)
    result = predict_next_outcome(history)
    
    return jsonify(result)

@app.route('/api/history', methods=['GET', 'POST', 'DELETE'])
@handle_errors
def handle_history_api():
    """Handle history API"""
    if request.method == 'POST':
        data = request.get_json()
        if not data:
            return jsonify({"error": "Please provide JSON data"}), 400
        
        if isinstance(data, list):
            history_data = [item.upper() for item in data if item.upper() in ['B', 'P', 'T']]
        else:
            history_data = validate_history_data(data)
        
        game_history.set_history(history_data)
        
        # Async training with reduced frequency
        if (len(history_data) >= MIN_TRAINING_DATA and 
            not model_manager.should_skip_training() and
            not model_manager.get_training_status()):
            
            def async_train():
                try:
                    model_manager.set_training_status(True)
                    success, message = train_simple_model(history_data)
                    logger.info(f"Async training: {message}")
                except Exception as e:
                    logger.error(f"Async training failed: {e}")
                finally:
                    model_manager.set_training_status(False)
            
            executor.submit(async_train)
        
        # Always update Markov chain
        update_markov_chain(history_data)
        
        return jsonify({
            "message": "History saved successfully",
            "records": len(history_data)
        }), 200
        
    elif request.method == 'GET':
        return jsonify(game_history.get_history()), 200
        
    elif request.method == 'DELETE':
        game_history.clear_history()
        model_manager.is_initialized = False
        return jsonify({"message": "History cleared successfully"}), 200

@app.route('/status', methods=['GET'])
@handle_errors
def status():
    """Check model status"""
    return jsonify({
        "model_loaded": model_manager.ml_model is not None,
        "encoder_loaded": model_manager.ml_label_encoder is not None,
        "current_history_length": game_history.size(),
        "is_initialized": model_manager.is_initialized,
        "is_training": model_manager.get_training_status(),
        "memory_optimized": True
    })

@app.route('/train', methods=['POST'])
@handle_errors
def train_model_endpoint():
    """Train model endpoint"""
    data = request.get_json()
    if not data:
        return jsonify({"error": "Please provide JSON data"}), 400
    
    history = validate_history_data(data)
    success, message = train_simple_model(history)
    
    if success:
        return jsonify({"message": message}), 200
    else:
        return jsonify({"error": message}), 400

@app.route('/recommendation', methods=['POST'])
@handle_errors
def get_recommendation():
    """Get betting recommendation"""
    data = request.get_json()
    if not data:
        return jsonify({"error": "Please provide JSON data"}), 400
    
    history = validate_history_data(data)
    result = predict_next_outcome(history)
    
    prediction = result["prediction"]
    confidence = result["confidence"]
    
    if prediction == "OBSERVE" or confidence < 0.4:
        recommendation = "Wait and observe"
        bet_amount = "No bet"
    elif confidence < 0.6:
        recommendation = f"Light bet on {prediction}"
        bet_amount = "Small"
    else:
        recommendation = f"Moderate bet on {prediction}"
        bet_amount = "Medium"
    
    return jsonify({
        "prediction": prediction,
        "probabilities": result["probabilities"],
        "confidence": confidence,
        "recommendation": recommendation,
        "bet_amount": bet_amount,
        "source_model": result["source"]
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check for Koyeb"""
    return jsonify({"status": "healthy", "timestamp": time.time()}), 200

# Error handlers
@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Resource not found"}), 404

# Initialize on startup
@app.before_first_request
def initialize():
    """Initialize on first request"""
    try:
        load_simple_models()
        logger.info("Application initialized successfully")
    except Exception as e:
        logger.error(f"Initialization error: {e}")

# Cleanup
import atexit
def cleanup():
    executor.shutdown(wait=False)
atexit.register(cleanup)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(
        host='0.0.0.0',
        port=port,
        debug=False,  # Always disable debug in production
        threaded=True
    )