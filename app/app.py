from flask import Flask, request, render_template_string, jsonify
import pickle
import numpy as np
import requests
import os

app = Flask(__name__)

# Load model - use path relative to this file
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'model.pkl')

with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

# Valid chromosomes and alleles
VALID_CHROMOSOMES = {str(i) for i in range(1, 23)} | {'X', 'Y'}
VALID_ALLELES = {'A', 'C', 'G', 'T'}

# Median values from training data for fallback
MEDIAN_VALUES = {'sift': 0.01, 'polyphen2': 0.95, 'revel': 0.5}

# Example variants for quick testing
EXAMPLE_VARIANTS = [
    {'chrom': '18', 'pos': '2697939', 'ref': 'A', 'alt': 'T', 'label': 'SMCHD1 (Pathogenic)'},
    {'chrom': '16', 'pos': '67942683', 'ref': 'G', 'alt': 'A', 'label': 'CTCF (Pathogenic)'},
    {'chrom': '17', 'pos': '43094464', 'ref': 'C', 'alt': 'T', 'label': 'BRCA1 region'},
]

HTML_TEMPLATE = r'''
<!DOCTYPE html>
<html>
<head>
    <title>Variant Pathogenicity Predictor</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            margin: 0;
            padding: 40px 20px;
        }
        .container {
            max-width: 600px;
            margin: 0 auto;
        }
        .card {
            background: white;
            border-radius: 16px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            padding: 32px;
            margin-bottom: 20px;
        }
        h1 {
            color: #1a1a2e;
            margin: 0 0 8px 0;
            font-size: 28px;
            font-weight: 700;
        }
        .subtitle {
            color: #666;
            margin: 0 0 20px 0;
            font-size: 14px;
        }

        /* Example buttons */
        .examples {
            margin-bottom: 20px;
        }
        .examples-label {
            font-size: 11px;
            font-weight: 600;
            color: #888;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 8px;
        }
        .example-btns {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .example-btn {
            background: #f0f0f0;
            border: 1px solid #ddd;
            padding: 6px 12px;
            border-radius: 6px;
            font-size: 12px;
            color: #555;
            cursor: pointer;
            transition: all 0.2s;
        }
        .example-btn:hover {
            background: #667eea;
            color: white;
            border-color: #667eea;
        }

        .form-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
        }
        .form-group {
            display: flex;
            flex-direction: column;
        }
        label {
            font-size: 12px;
            font-weight: 600;
            color: #555;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 6px;
        }
        input {
            padding: 12px 14px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 16px;
            transition: border-color 0.2s, box-shadow 0.2s;
        }
        input:focus {
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }
        input::placeholder { color: #aaa; }
        input.invalid {
            border-color: #e03131;
            background: #fff5f5;
        }
        .field-error {
            color: #e03131;
            font-size: 11px;
            margin-top: 4px;
        }
        button[type="submit"] {
            grid-column: 1 / -1;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 14px 24px;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
            margin-top: 8px;
            position: relative;
        }
        button[type="submit"]:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
        }
        button[type="submit"]:active:not(:disabled) { transform: translateY(0); }
        button[type="submit"]:disabled {
            opacity: 0.7;
            cursor: not-allowed;
        }

        /* Loading spinner */
        .spinner {
            display: none;
            width: 20px;
            height: 20px;
            border: 2px solid rgba(255,255,255,0.3);
            border-top-color: white;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
            margin-right: 8px;
        }
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
        .loading .spinner { display: inline-block; }
        .loading .btn-text { margin-left: 8px; }
        .btn-content {
            display: flex;
            align-items: center;
            justify-content: center;
        }

        /* Results Section */
        .results-card {
            background: white;
            border-radius: 16px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            overflow: hidden;
        }
        .variant-header {
            background: #f8f9fa;
            padding: 16px 24px;
            border-bottom: 1px solid #eee;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 12px;
        }
        .variant-id {
            font-family: 'SF Mono', Monaco, 'Courier New', monospace;
            font-size: 14px;
            color: #667eea;
            background: #eef1ff;
            padding: 4px 10px;
            border-radius: 4px;
        }
        .gene-badge {
            background: #d4edda;
            color: #155724;
            padding: 4px 10px;
            border-radius: 4px;
            font-size: 13px;
            font-weight: 600;
        }
        .rsid-badge {
            background: #fff3cd;
            color: #856404;
            padding: 4px 10px;
            border-radius: 4px;
            font-size: 13px;
            font-family: 'SF Mono', Monaco, 'Courier New', monospace;
        }
        .external-links {
            margin-left: auto;
            display: flex;
            gap: 8px;
        }
        .ext-link {
            font-size: 11px;
            color: #667eea;
            text-decoration: none;
            padding: 4px 8px;
            border: 1px solid #667eea;
            border-radius: 4px;
            transition: all 0.2s;
        }
        .ext-link:hover {
            background: #667eea;
            color: white;
        }

        .scores-section {
            padding: 24px;
        }
        .scores-section h3 {
            margin: 0 0 16px 0;
            font-size: 14px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: #888;
        }
        .score-row {
            padding: 16px 0;
            border-bottom: 1px solid #f0f0f0;
        }
        .score-row:last-child { border-bottom: none; }
        .score-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }
        .score-name {
            font-weight: 600;
            color: #333;
        }
        .score-value {
            font-family: 'SF Mono', Monaco, 'Courier New', monospace;
            font-size: 18px;
            font-weight: 600;
            color: #1a1a2e;
        }
        .score-value.fallback {
            color: #f59f00;
        }
        .fallback-badge {
            display: inline-block;
            background: #fff3cd;
            color: #856404;
            font-size: 9px;
            padding: 2px 6px;
            border-radius: 3px;
            margin-left: 8px;
            font-family: -apple-system, BlinkMacSystemFont, sans-serif;
            font-weight: 600;
            text-transform: uppercase;
        }

        /* Score interpretation bar */
        .score-bar-container {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .score-bar {
            flex: 1;
            height: 8px;
            background: linear-gradient(to right, #51cf66, #fcc419, #ff6b6b);
            border-radius: 4px;
            position: relative;
        }
        .score-bar.inverted {
            background: linear-gradient(to right, #ff6b6b, #fcc419, #51cf66);
        }
        .score-marker {
            position: absolute;
            top: -4px;
            width: 16px;
            height: 16px;
            background: white;
            border: 3px solid #333;
            border-radius: 50%;
            transform: translateX(-50%);
            box-shadow: 0 2px 4px rgba(0,0,0,0.2);
        }
        .score-labels {
            display: flex;
            justify-content: space-between;
            font-size: 10px;
            color: #999;
            margin-top: 4px;
        }
        .interpretation {
            font-size: 12px;
            padding: 3px 8px;
            border-radius: 4px;
            font-weight: 500;
        }
        .interp-benign { background: #d4edda; color: #155724; }
        .interp-uncertain { background: #fff3cd; color: #856404; }
        .interp-damaging { background: #f8d7da; color: #721c24; }

        /* Warning banner */
        .warning {
            background: #fff3cd;
            border: 1px solid #ffc107;
            color: #856404;
            padding: 12px 16px;
            border-radius: 8px;
            margin: 16px 24px;
            font-size: 13px;
            display: flex;
            align-items: flex-start;
            gap: 10px;
        }
        .warning-icon {
            font-size: 16px;
            flex-shrink: 0;
        }

        /* Prediction Result */
        .prediction {
            padding: 24px;
            text-align: center;
        }
        .prediction.pathogenic {
            background: linear-gradient(135deg, #ff6b6b 0%, #ee5a5a 100%);
        }
        .prediction.benign {
            background: linear-gradient(135deg, #51cf66 0%, #40c057 100%);
        }
        .prediction-label {
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: rgba(255,255,255,0.8);
            margin-bottom: 4px;
        }
        .prediction-value {
            font-size: 32px;
            font-weight: 700;
            color: white;
            margin-bottom: 8px;
        }
        .confidence {
            font-size: 14px;
            color: rgba(255,255,255,0.9);
        }
        .confidence-bar {
            height: 6px;
            background: rgba(255,255,255,0.3);
            border-radius: 3px;
            margin-top: 12px;
            overflow: hidden;
        }
        .confidence-fill {
            height: 100%;
            background: white;
            border-radius: 3px;
        }

        /* Error */
        .error {
            background: #fff5f5;
            border: 1px solid #ffcccc;
            color: #c92a2a;
            padding: 16px 20px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .error-icon {
            font-size: 20px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="card">
            <h1>Variant Pathogenicity Predictor</h1>
            <p class="subtitle">Enter a genetic variant to predict pathogenicity using ML</p>

            <div class="examples">
                <div class="examples-label">Try an example</div>
                <div class="example-btns">
                    {% for ex in examples %}
                    <button type="button" class="example-btn"
                            onclick="fillExample('{{ ex.chrom }}', '{{ ex.pos }}', '{{ ex.ref }}', '{{ ex.alt }}')">
                        {{ ex.label }}
                    </button>
                    {% endfor %}
                </div>
            </div>

            <form method="POST" id="predictForm">
                <div class="form-grid">
                    <div class="form-group">
                        <label>Chromosome</label>
                        <input type="text" name="chrom" id="chrom" value="{{ chrom or '' }}"
                               placeholder="1-22, X, or Y" required
                               class="{{ 'invalid' if field_errors and field_errors.chrom else '' }}">
                        {% if field_errors and field_errors.chrom %}
                        <span class="field-error">{{ field_errors.chrom }}</span>
                        {% endif %}
                    </div>
                    <div class="form-group">
                        <label>Position</label>
                        <input type="text" name="pos" id="pos" value="{{ pos or '' }}"
                               placeholder="e.g., 43094464" required
                               class="{{ 'invalid' if field_errors and field_errors.pos else '' }}">
                        {% if field_errors and field_errors.pos %}
                        <span class="field-error">{{ field_errors.pos }}</span>
                        {% endif %}
                    </div>
                    <div class="form-group">
                        <label>Reference Allele</label>
                        <input type="text" name="ref" id="ref" value="{{ ref or '' }}"
                               placeholder="A, C, G, or T" required maxlength="1"
                               class="{{ 'invalid' if field_errors and field_errors.ref else '' }}">
                        {% if field_errors and field_errors.ref %}
                        <span class="field-error">{{ field_errors.ref }}</span>
                        {% endif %}
                    </div>
                    <div class="form-group">
                        <label>Alternate Allele</label>
                        <input type="text" name="alt" id="alt" value="{{ alt or '' }}"
                               placeholder="A, C, G, or T" required maxlength="1"
                               class="{{ 'invalid' if field_errors and field_errors.alt else '' }}">
                        {% if field_errors and field_errors.alt %}
                        <span class="field-error">{{ field_errors.alt }}</span>
                        {% endif %}
                    </div>
                    <button type="submit" id="submitBtn">
                        <span class="btn-content">
                            <span class="spinner"></span>
                            <span class="btn-text">Predict Pathogenicity</span>
                        </span>
                    </button>
                </div>
            </form>
        </div>

        {% if error %}
        <div class="card">
            <div class="error">
                <span class="error-icon">!</span>
                <span>{{ error }}</span>
            </div>
        </div>
        {% endif %}

        {% if scores %}
        <div class="results-card">
            <div class="variant-header">
                <span class="variant-id">{{ variant_id }}</span>
                {% if gene_name %}
                <span class="gene-badge">{{ gene_name }}</span>
                {% endif %}
                {% if rsid %}
                <span class="rsid-badge">{{ rsid }}</span>
                {% endif %}
                <div class="external-links">
                    {% if rsid %}
                    <a href="https://www.ncbi.nlm.nih.gov/snp/{{ rsid }}" target="_blank" class="ext-link">dbSNP</a>
                    {% endif %}
                    <a href="https://www.ncbi.nlm.nih.gov/clinvar/?term={{ variant_id }}" target="_blank" class="ext-link">ClinVar</a>
                    {% if gene_name %}
                    <a href="https://www.genecards.org/cgi-bin/carddisp.pl?gene={{ gene_name }}" target="_blank" class="ext-link">GeneCards</a>
                    {% endif %}
                </div>
            </div>

            {% if fallback_used %}
            <div class="warning">
                <span class="warning-icon">&#9888;</span>
                <span>Some scores were not available. Median values used as fallback (marked in orange).</span>
            </div>
            {% endif %}

            <div class="scores-section">
                <h3>Prediction Scores</h3>

                <!-- SIFT -->
                <div class="score-row">
                    <div class="score-header">
                        <span class="score-name">SIFT</span>
                        <span class="score-value {{ 'fallback' if scores.sift is none else '' }}">
                            {{ "%.4f"|format(scores.sift if scores.sift is not none else medians.sift) }}
                            {% if scores.sift is none %}<span class="fallback-badge">Fallback</span>{% endif %}
                        </span>
                    </div>
                    {% set sift_val = scores.sift if scores.sift is not none else medians.sift %}
                    <div class="score-bar-container">
                        <div class="score-bar inverted">
                            <div class="score-marker" style="left: {{ (sift_val * 100)|round }}%"></div>
                        </div>
                        {% if sift_val <= 0.05 %}
                        <span class="interpretation interp-damaging">Damaging</span>
                        {% elif sift_val <= 0.1 %}
                        <span class="interpretation interp-uncertain">Uncertain</span>
                        {% else %}
                        <span class="interpretation interp-benign">Tolerated</span>
                        {% endif %}
                    </div>
                    <div class="score-labels"><span>Damaging (0)</span><span>Tolerated (1)</span></div>
                </div>

                <!-- PolyPhen-2 -->
                <div class="score-row">
                    <div class="score-header">
                        <span class="score-name">PolyPhen-2</span>
                        <span class="score-value {{ 'fallback' if scores.polyphen2 is none else '' }}">
                            {{ "%.4f"|format(scores.polyphen2 if scores.polyphen2 is not none else medians.polyphen2) }}
                            {% if scores.polyphen2 is none %}<span class="fallback-badge">Fallback</span>{% endif %}
                        </span>
                    </div>
                    {% set pp2_val = scores.polyphen2 if scores.polyphen2 is not none else medians.polyphen2 %}
                    <div class="score-bar-container">
                        <div class="score-bar">
                            <div class="score-marker" style="left: {{ (pp2_val * 100)|round }}%"></div>
                        </div>
                        {% if pp2_val >= 0.909 %}
                        <span class="interpretation interp-damaging">Prob. Damaging</span>
                        {% elif pp2_val >= 0.447 %}
                        <span class="interpretation interp-uncertain">Poss. Damaging</span>
                        {% else %}
                        <span class="interpretation interp-benign">Benign</span>
                        {% endif %}
                    </div>
                    <div class="score-labels"><span>Benign (0)</span><span>Damaging (1)</span></div>
                </div>

                <!-- REVEL -->
                <div class="score-row">
                    <div class="score-header">
                        <span class="score-name">REVEL</span>
                        <span class="score-value {{ 'fallback' if scores.revel is none else '' }}">
                            {{ "%.4f"|format(scores.revel if scores.revel is not none else medians.revel) }}
                            {% if scores.revel is none %}<span class="fallback-badge">Fallback</span>{% endif %}
                        </span>
                    </div>
                    {% set revel_val = scores.revel if scores.revel is not none else medians.revel %}
                    <div class="score-bar-container">
                        <div class="score-bar">
                            <div class="score-marker" style="left: {{ (revel_val * 100)|round }}%"></div>
                        </div>
                        {% if revel_val >= 0.75 %}
                        <span class="interpretation interp-damaging">Pathogenic</span>
                        {% elif revel_val >= 0.5 %}
                        <span class="interpretation interp-uncertain">Uncertain</span>
                        {% else %}
                        <span class="interpretation interp-benign">Benign</span>
                        {% endif %}
                    </div>
                    <div class="score-labels"><span>Benign (0)</span><span>Pathogenic (1)</span></div>
                </div>
            </div>

            {% if prediction is not none %}
            <div class="prediction {{ 'pathogenic' if prediction == 1 else 'benign' }}">
                <div class="prediction-label">ML Prediction</div>
                <div class="prediction-value">{{ 'Pathogenic' if prediction == 1 else 'Benign' }}</div>
                <div class="confidence">{{ "%.1f"|format(confidence * 100) }}% confidence</div>
                <div class="confidence-bar">
                    <div class="confidence-fill" style="width: {{ "%.0f"|format(confidence * 100) }}%"></div>
                </div>
            </div>
            {% endif %}
        </div>
        {% endif %}
    </div>

    <script>
        function fillExample(chrom, pos, ref, alt) {
            document.getElementById('chrom').value = chrom;
            document.getElementById('pos').value = pos;
            document.getElementById('ref').value = ref;
            document.getElementById('alt').value = alt;
        }

        document.getElementById('predictForm').addEventListener('submit', function(e) {
            var btn = document.getElementById('submitBtn');
            var isValid = validateForm();
            if (isValid) {
                btn.classList.add('loading');
                btn.disabled = true;
            } else {
                e.preventDefault();
            }
        });

        function validateForm() {
            var valid = true;
            var chrom = document.getElementById('chrom').value.trim().toUpperCase().replace('CHR', '');
            var pos = document.getElementById('pos').value.trim();
            var ref = document.getElementById('ref').value.trim().toUpperCase();
            var alt = document.getElementById('alt').value.trim().toUpperCase();

            var validChroms = ['1','2','3','4','5','6','7','8','9','10','11','12','13','14','15','16','17','18','19','20','21','22','X','Y'];
            var validAlleles = ['A','C','G','T'];

            document.querySelectorAll('input').forEach(function(el) {
                el.classList.remove('invalid');
            });

            if (validChroms.indexOf(chrom) === -1) {
                document.getElementById('chrom').classList.add('invalid');
                valid = false;
            }
            if (!/^\d+$/.test(pos) || parseInt(pos) <= 0) {
                document.getElementById('pos').classList.add('invalid');
                valid = false;
            }
            if (validAlleles.indexOf(ref) === -1) {
                document.getElementById('ref').classList.add('invalid');
                valid = false;
            }
            if (validAlleles.indexOf(alt) === -1) {
                document.getElementById('alt').classList.add('invalid');
                valid = false;
            }
            if (ref === alt && ref !== '') {
                document.getElementById('ref').classList.add('invalid');
                document.getElementById('alt').classList.add('invalid');
                valid = false;
            }
            return valid;
        }
    </script>
</body>
</html>
'''


def validate_input(chrom, pos, ref, alt):
    """Validate variant input fields. Returns dict of field errors."""
    errors = {}
    if chrom not in VALID_CHROMOSOMES:
        errors['chrom'] = "Must be 1-22, X, or Y"
    if not pos.isdigit() or int(pos) <= 0:
        errors['pos'] = "Must be a positive number"
    if ref not in VALID_ALLELES:
        errors['ref'] = "Must be A, C, G, or T"
    if alt not in VALID_ALLELES:
        errors['alt'] = "Must be A, C, G, or T"
    if ref and alt and ref == alt and 'ref' not in errors and 'alt' not in errors:
        errors['alt'] = "Must differ from reference"
    return errors


def fetch_variant_data(chrom, pos, ref, alt):
    """Fetch scores and metadata from myvariant.info API."""
    variant_id = f"chr{chrom}:g.{pos}{ref}>{alt}"
    url = f"https://myvariant.info/v1/variant/{variant_id}?fields=dbnsfp.sift,dbnsfp.polyphen2,dbnsfp.revel,dbnsfp.genename,dbsnp.rsid"

    response = requests.get(url, timeout=10)

    if response.status_code == 404:
        return None, variant_id, None, None, "Variant not found in database"

    response.raise_for_status()
    data = response.json()

    if 'error' in data:
        return None, variant_id, None, None, data.get('error', 'Unknown error')

    dbnsfp = data.get('dbnsfp', {})
    dbsnp = data.get('dbsnp', {})

    def get_value(obj, *keys):
        for key in keys:
            if obj is None:
                return None
            obj = obj.get(key) if isinstance(obj, dict) else None
        if isinstance(obj, list):
            return obj[0] if obj else None
        return obj

    scores = {
        'sift': get_value(dbnsfp, 'sift', 'score'),
        'polyphen2': get_value(dbnsfp, 'polyphen2', 'hdiv', 'score'),
        'revel': get_value(dbnsfp, 'revel', 'score'),
    }

    gene_name = get_value(dbnsfp, 'genename')
    rsid = get_value(dbsnp, 'rsid')

    return scores, variant_id, gene_name, rsid, None


def make_prediction(scores):
    """Run ML model on scores, using fallbacks for missing values."""
    sift = scores['sift'] if scores['sift'] is not None else MEDIAN_VALUES['sift']
    polyphen2 = scores['polyphen2'] if scores['polyphen2'] is not None else MEDIAN_VALUES['polyphen2']
    revel = scores['revel'] if scores['revel'] is not None else MEDIAN_VALUES['revel']

    features = np.array([[sift, polyphen2, revel]])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    confidence = probabilities[prediction]

    return int(prediction), float(confidence)


@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    confidence = None
    scores = None
    variant_id = None
    gene_name = None
    rsid = None
    error = None
    field_errors = None
    fallback_used = False
    chrom = None
    pos = None
    ref = None
    alt = None

    if request.method == 'POST':
        chrom = request.form['chrom'].strip().upper().replace('CHR', '')
        pos = request.form['pos'].strip()
        ref = request.form['ref'].strip().upper()
        alt = request.form['alt'].strip().upper()

        field_errors = validate_input(chrom, pos, ref, alt)

        if field_errors:
            return render_template_string(
                HTML_TEMPLATE,
                prediction=None, confidence=None, scores=None,
                variant_id=None, gene_name=None, rsid=None,
                error=None, field_errors=field_errors,
                fallback_used=False, medians=MEDIAN_VALUES,
                examples=EXAMPLE_VARIANTS,
                chrom=chrom, pos=pos, ref=ref, alt=alt
            )

        try:
            scores, variant_id, gene_name, rsid, api_error = fetch_variant_data(chrom, pos, ref, alt)

            if api_error:
                error = api_error
            elif scores:
                fallback_used = any(scores[k] is None for k in ['sift', 'polyphen2', 'revel'])
                prediction, confidence = make_prediction(scores)
            else:
                error = "No scores available for this variant"

        except requests.exceptions.Timeout:
            error = "API request timed out. Please try again."
        except requests.exceptions.RequestException as e:
            error = f"Failed to fetch variant data: {str(e)}"

    return render_template_string(
        HTML_TEMPLATE,
        prediction=prediction, confidence=confidence, scores=scores,
        variant_id=variant_id, gene_name=gene_name, rsid=rsid,
        error=error, field_errors=field_errors,
        fallback_used=fallback_used, medians=MEDIAN_VALUES,
        examples=EXAMPLE_VARIANTS,
        chrom=chrom, pos=pos, ref=ref, alt=alt
    )


@app.route('/api/predict', methods=['GET', 'POST'])
def api_predict():
    """JSON API endpoint for programmatic access."""
    # Get parameters from query string or form data
    if request.method == 'POST':
        data = request.get_json() or request.form
    else:
        data = request.args

    chrom = data.get('chrom', '').strip().upper().replace('CHR', '')
    pos = data.get('pos', '').strip()
    ref = data.get('ref', '').strip().upper()
    alt = data.get('alt', '').strip().upper()

    # Validate
    errors = validate_input(chrom, pos, ref, alt)
    if errors:
        return jsonify({'error': 'Validation failed', 'details': errors}), 400

    try:
        scores, variant_id, gene_name, rsid, api_error = fetch_variant_data(chrom, pos, ref, alt)

        if api_error:
            return jsonify({'error': api_error, 'variant_id': variant_id}), 404

        if not scores:
            return jsonify({'error': 'No scores available', 'variant_id': variant_id}), 404

        fallback_used = any(scores[k] is None for k in ['sift', 'polyphen2', 'revel'])
        prediction, confidence = make_prediction(scores)

        return jsonify({
            'variant_id': variant_id,
            'gene': gene_name,
            'rsid': rsid,
            'scores': {
                'sift': scores['sift'],
                'polyphen2': scores['polyphen2'],
                'revel': scores['revel'],
            },
            'prediction': 'Pathogenic' if prediction == 1 else 'Benign',
            'prediction_code': prediction,
            'confidence': round(confidence, 4),
            'fallback_used': fallback_used,
        })

    except requests.exceptions.Timeout:
        return jsonify({'error': 'API timeout'}), 504
    except requests.exceptions.RequestException as e:
        return jsonify({'error': f'API error: {str(e)}'}), 502


if __name__ == '__main__':
    app.run(debug=True, port=5000)
