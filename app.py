import os
import certifi # Library tambahan untuk mengatasi masalah SSL lintas OS (Windows/Linux)
from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
import joblib
import pandas as pd
import numpy as np
import json

# --- Konfigurasi Aplikasi ---
app = Flask(__name__)

# 1. SECRET KEY: Mengambil dari Environment Variable (Aman untuk Vercel)
# Jika tidak ada (misal di lokal), gunakan kunci fallback
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'kunci-rahasia-super-aman-ganti-ini')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# 2. DATABASE URL: Mengambil dari Environment Variable
db_url = os.environ.get('DATABASE_URL')

if db_url:
    # Memastikan driver yang digunakan adalah pymysql (paling stabil untuk Vercel)
    if db_url.startswith("mysql://"):
        db_url = db_url.replace("mysql://", "mysql+pymysql://", 1)
    elif "mysqlconnector" in db_url:
        db_url = db_url.replace("mysqlconnector", "pymysql")
else:
    # Fallback jika dijalankan di lokal tanpa Environment Variable
    print("WARNING: DATABASE_URL tidak ditemukan. Mencoba menggunakan koneksi lokal.")
    # Silakan ubah bagian ini jika password root lokal Anda bukan kosong
    db_url = 'mysql+pymysql://root:@localhost/db_klasifikasi_pkh'

app.config['SQLALCHEMY_DATABASE_URI'] = db_url

# 3. KONFIGURASI ENGINE: Menangani Serverless (Vercel) & SSL (TiDB Cloud)
engine_options = {
    "pool_pre_ping": True, # Memeriksa koneksi sebelum digunakan (mencegah error MySQL gone away)
    "pool_recycle": 300,   # Me-refresh koneksi setiap 5 menit
}

# Jika URL mengarah ke TiDB Cloud, otomatis aktifkan SSL dengan certifi
if db_url and "tidbcloud" in db_url:
    engine_options["connect_args"] = {
        "ssl": {
            "ca": certifi.where() # Otomatis mencari path sertifikat yang benar baik di Windows maupun Vercel
        }
    }

app.config['SQLALCHEMY_ENGINE_OPTIONS'] = engine_options

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)

# --- Memuat Model & Encoder ---
try:
    model = joblib.load('model.joblib')
    encoder = joblib.load('encoder.joblib')
    print("Model dan Encoder berhasil dimuat.")
except FileNotFoundError:
    print("Error: File model.joblib atau encoder.joblib tidak ditemukan.")
    print("Pastikan Anda sudah menjalankan 'train_model.py' terlebih dahulu.")
    model = None
    encoder = None

# --- Model Database (Tabel User) ---
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)

    def __init__(self, username, password):
        self.username = username
        self.password = bcrypt.generate_password_hash(password).decode('utf-8')

    def check_password(self, password):
        return bcrypt.check_password_hash(self.password, password)

# --- Routes (Halaman Web) ---

@app.route('/')
def home():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('index.html', username=session['username'], form_data={})

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['username'] = user.username
            flash('Login berhasil!', 'success')
            return redirect(url_for('matrix'))
        else:
            flash('Login Gagal. Cek kembali username dan password Anda.', 'danger')
            
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        existing_user = User.query.filter_by(username=username).first()
        if existing_user:
            flash('Username sudah digunakan.', 'danger')
            return redirect(url_for('register'))
            
        new_user = User(username=username, password=password)
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registrasi berhasil! Silakan login.', 'success')
        return redirect(url_for('login'))
        
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    session.pop('username', None)
    flash('Anda telah logout.', 'info')
    return redirect(url_for('login'))

@app.route('/prediksi-manual', methods=['GET','POST'])
def prediksi_manual():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    hasil_sistem = hasil_manusia = probabilitas = None

    if request.method == 'POST':
        jk = request.form['jenis_kelamin']
        pendidikan = request.form['pendidikan']
        pekerjaan = request.form['pekerjaan']
        tanggungan = int(request.form['jumlah_tanggungan'])

        data = pd.DataFrame([[jk, pendidikan, pekerjaan, tanggungan]],
            columns=['JENIS KELAMIN','PENDIDIKAN','PEKERJAAN','JUMLAH TANGGUNGAN']
        )
        
        data_enc = encoder.transform(data)
        data_enc[data_enc < 0] = 0 
        
        hasil_sistem = model.predict(data_enc)[0]

        proba = model.predict_proba(data_enc)
        ya_index = np.where(model.classes_ == 'YA')[0][0]
        probabilitas = f"{proba[0][ya_index]*100:.2f}%"

        if tanggungan >= 3 and ('SD' in pendidikan or 'SLTP' in pendidikan):
            hasil_manusia = 'YA'
        else:
            hasil_manusia = 'TIDAK'

    return render_template(
        'prediksi_manual.html',
        username=session['username'],
        hasil_sistem=hasil_sistem,
        hasil_manusia=hasil_manusia,
        probabilitas=probabilitas
    )

@app.route('/data-processing')
def data_processing():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    df_raw = pd.read_csv('DATA_KOTA_LINTANG_baru.csv').head(10) 
    data_mentah = df_raw.copy().values.tolist()

    df_raw['PKH'] = df_raw['PKH'].fillna(0)
    df_raw['BPNT'] = df_raw['BPNT'].fillna(0)
    df_raw['STATUS_BANTUAN'] = np.where(
        (df_raw['PKH'] == 1) | (df_raw['BPNT'] == 1), 'YA', 'TIDAK'
    )
    
    features = ['JENIS KELAMIN', 'PENDIDIKAN', 'PEKERJAAN', 'JUMLAH TANGGUNGAN']
    X = df_raw[features]
    X_encoded = encoder.transform(X)
    
    data_hasil = []
    for i in range(len(df_raw)):
        row = list(X_encoded[i]) + [df_raw['STATUS_BANTUAN'].iloc[i]]
        data_hasil.append(row)

    return render_template('data_processing.html', 
                           username=session['username'],
                           headers_raw=df_raw.columns.tolist(),
                           data_mentah=data_mentah,
                           headers_proc=features + ['STATUS_BANTUAN'],
                           data_hasil=data_hasil)

@app.route('/predict', methods=['POST'])
def predict():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        if not model or not encoder:
             flash('Model tidak ditemukan. Hubungi administrator.', 'danger')
             return redirect(url_for('home'))

        try:
            jenis_kelamin = request.form['jenis_kelamin']
            pendidikan = request.form['pendidikan']
            pekerjaan = request.form['pekerjaan']
            jumlah_tanggungan = int(request.form['jumlah_tanggungan'])

            data_input = pd.DataFrame([[
                jenis_kelamin, pendidikan, pekerjaan, jumlah_tanggungan
            ]], columns=['JENIS KELAMIN', 'PENDIDIKAN', 'PEKERJAAN', 'JUMLAH TANGGUNGAN'])

            data_encoded = encoder.transform(data_input)
            prediksi = model.predict(data_encoded)
            hasil_prediksi = prediksi[0] 
            
            probabilitas = model.predict_proba(data_encoded)
            ya_index = np.where(model.classes_ == 'YA')[0][0]
            prob_ya = probabilitas[0][ya_index]
            
            return render_template(
                'index.html', 
                username=session['username'],
                prediction_result=hasil_prediksi,
                prediction_prob=f"{prob_ya * 100:.2f}%",
                form_data=request.form
            )

        except Exception as e:
            print(f"Error saat prediksi: {e}")
            flash(f'Terjadi error saat prediksi: {e}', 'danger')
            return redirect(url_for('home'))

@app.route('/evaluasi')
def evaluasi():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    try:
        with open('evaluasi_metrics.json', 'r') as f:
            metrics = json.load(f)
    except FileNotFoundError:
        flash("File 'evaluasi_metrics.json' tidak ditemukan. Jalankan 'train_model.py' terlebih dahulu.", 'danger')
        metrics = {
            'accuracy': 'N/A',
            'report': {}
        }
    
    return render_template('evaluasi.html', username=session['username'], metrics=metrics)


@app.route('/matrix')
def matrix():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    return render_template('matrix.html', username=session['username'])


if __name__ == '__main__':
    print(">>> MAIN BLOCK DIJALANKAN <<<")
    with app.app_context():
        # Hanya membuat tabel jika dijalankan secara lokal
        db.create_all()
        print("Database tables checked/created.")
    app.run(debug=True)
