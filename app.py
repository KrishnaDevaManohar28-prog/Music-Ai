from flask import Flask, request, render_template, send_file, jsonify
from flask_cors import CORS
import os, subprocess

app = Flask(__name__)
CORS(app)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    try:
        file = request.files['file']
        file.save(os.path.join('data', file.filename))
        subprocess.run(['python', '1_preprocess.py'], check=True)
        subprocess.run(['python', '3_generate.py'])
        output_dir = os.path.join('.', 'output')
        mid_files = [os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith('.mid')]
        if not mid_files:
            return jsonify({'error': 'No MIDI file found'}), 500
        newest = sorted(mid_files, key=os.path.getmtime)[-1]
        return send_file(os.path.abspath(newest), as_attachment=True, download_name='generated.mid')
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
