import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os

# Configuração da página
st.set_page_config(
    page_title="Preditor de Diabetes - Modelo Campeão (MLP)",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilização visual personalizada
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: bold;
        color: #1f3a60;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 12px;
        border-left: 4px solid #3498db;
        margin-bottom: 10px;
    }
    .result-positive {
        background-color: #fde8e8;
        border: 2px solid #e74c3c;
        border-radius: 10px;
        padding: 20px;
        color: #900;
        text-align: center;
    }
    .result-negative {
        background-color: #eafaf1;
        border: 2px solid #2ecc71;
        border-radius: 10px;
        padding: 20px;
        color: #1e8449;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Carregamento do Modelo e dos Metadados (Pickle)
# -----------------------------------------------------------------------------
@st.cache_resource
def carregar_modelo():
    caminho_modelo = "modelo_campeao_mlp.pkl"
    if not os.path.exists(caminho_modelo):
        st.error(f"Arquivo '{caminho_modelo}' não encontrado! Execute o notebook primeiro para exportar o modelo.")
        st.stop()
    with open(caminho_modelo, "rb") as f:
        artefatos = pickle.load(f)
    return artefatos

artefatos = carregar_modelo()
modelo = artefatos['model']
scaler = artefatos['scaler']
features = artefatos['features']
bounds = artefatos['bounds']

# -----------------------------------------------------------------------------
# Cabeçalho da Aplicação
# -----------------------------------------------------------------------------
st.markdown('<div class="main-title">Sistema de Predição e Triagem de Diabetes Mellitus</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Aplicação interativa baseada no <b>Modelo Campeão (Rede Neural MLP - Acurácia: 97,08%, AUC: 0,98)</b> do artigo (CBIC 2025).</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Barra Lateral: Exemplos Predefinidos (Presets)
# -----------------------------------------------------------------------------
st.sidebar.header("Exemplos Predefinidos")
st.sidebar.markdown("Selecione um perfil clínico para carregar valores automaticamente nos controles deslizantes:")

opcao_exemplo = st.sidebar.radio(
    "Escolha um caso de teste:",
    (
        "Personalizado (Manual)",
        "Caso 1: Paciente Saudável (Baixo Risco)",
        "Caso 2: Paciente em Atenção (Pré-diabetes)",
        "Caso 3: Paciente com Padrão de Diabetes (Alto Risco)"
    ),
    index=0
)

# Valores padrão conforme a escolha do preset
if opcao_exemplo == "Caso 1: Paciente Saudável (Baixo Risco)":
    padrao_glicose = 90.0
    padrao_hba1c = 5.0
    padrao_idade = 30.0
    padrao_imc = 22.5
    padrao_hipertensao = 0
elif opcao_exemplo == "Caso 2: Paciente em Atenção (Pré-diabetes)":
    padrao_glicose = 120.0
    padrao_hba1c = 6.1
    padrao_idade = 55.0
    padrao_imc = 29.0
    padrao_hipertensao = 0
elif opcao_exemplo == "Caso 3: Paciente com Padrão de Diabetes (Alto Risco)":
    padrao_glicose = 220.0
    padrao_hba1c = 8.2
    padrao_idade = 68.0
    padrao_imc = 36.4
    padrao_hipertensao = 1
else:
    # Valores médios da base de dados
    padrao_glicose = float(round(bounds['blood_glucose_level']['mean'], 1))
    padrao_hba1c = float(round(bounds['hba1c_level']['mean'], 1))
    padrao_idade = float(round(bounds['age']['mean'], 1))
    padrao_imc = float(round(bounds['bmi']['mean'], 1))
    padrao_hipertensao = 0


# -----------------------------------------------------------------------------
# Abas de Navegação: Triagem Clínica vs Avaliação dos Modelos (Curvas ROC)
# -----------------------------------------------------------------------------
tab_triagem, tab_roc = st.tabs([
    " Triagem Clínica Interativa", 
    ""
])

# =============================================================================
# ABA 1: Triagem Clínica Interativa
# =============================================================================
with tab_triagem:
    st.subheader("Painel de Parâmetros Clínicos do Paciente")
    st.caption("Ajuste os valores deslizando a barra. Os limites mínimo e máximo refletem os extremos reais da base de treino.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Biomarcadores Glicêmicos (Maiores Pesos no SHAP)")
        
        # 1. Glicemia de Jejum
        b_glic = bounds['blood_glucose_level']
        st.metric(
            label="Nível de Glicose no Sangue (blood_glucose_level)",
            value=f"{b_glic['mean']:.1f} mg/dL (Média)",
            help=f"Faixa na base: Mín: {b_glic['min']:.0f} mg/dL | Máx: {b_glic['max']:.0f} mg/dL"
        )
        val_glicose = st.slider(
            "Ajuste da Glicose no Sangue (mg/dL):",
            min_value=float(b_glic['min']),
            max_value=float(b_glic['max']),
            value=float(padrao_glicose),
            step=1.0,
            help="Glicemia normal em jejum: < 100 mg/dL | Pré-diabetes: 100 a 125 mg/dL | Diabetes: >= 126 mg/dL."
        )
        st.caption(f"*Limites do Dataset:* Mínimo: **{b_glic['min']:.0f}** | Média: **{b_glic['mean']:.1f}** | Máximo: **{b_glic['max']:.0f} mg/dL**")

        st.write("")

        # 2. Hemoglobina Glicada
        b_hba = bounds['hba1c_level']
        st.metric(
            label="Hemoglobina Glicada - HbA1c (hba1c_level)",
            value=f"{b_hba['mean']:.2f}% (Média)",
            help=f"Faixa na base: Mín: {b_hba['min']:.1f}% | Máx: {b_hba['max']:.1f}%"
        )
        val_hba1c = st.slider(
            "Ajuste da Hemoglobina Glicada (%):",
            min_value=float(b_hba['min']),
            max_value=float(b_hba['max']),
            value=float(padrao_hba1c),
            step=0.1,
            help="HbA1c normal: < 5.7% | Pré-diabetes: 5.7% a 6.4% | Diabetes: >= 6.5%."
        )
        st.caption(f"*Limites do Dataset:* Mínimo: **{b_hba['min']:.1f}%** | Média: **{b_hba['mean']:.2f}%** | Máximo: **{b_hba['max']:.1f}%**")

    with col2:
        st.markdown("### Fatores Fisiológicos e Comorbidades")

        # 3. Idade
        b_idade = bounds['age']
        st.metric(
            label="Idade do Paciente (age)",
            value=f"{b_idade['mean']:.1f} anos (Média)",
            help=f"Faixa na base: Mín: {b_idade['min']:.1f} | Máx: {b_idade['max']:.0f} anos"
        )
        val_idade = st.slider(
            "Ajuste da Idade (anos):",
            min_value=float(b_idade['min']),
            max_value=float(b_idade['max']),
            value=float(padrao_idade),
            step=1.0
        )
        st.caption(f"*Limites do Dataset:* Mínimo: **{b_idade['min']:.1f}** | Média: **{b_idade['mean']:.1f}** | Máximo: **{b_idade['max']:.0f} anos**")

        st.write("")

        # 4. IMC
        b_imc = bounds['bmi']
        st.metric(
            label="Índice de Massa Corporal - IMC (bmi)",
            value=f"{b_imc['mean']:.1f} kg/m² (Média)",
            help=f"Faixa na base: Mín: {b_imc['min']:.1f} | Máx: {b_imc['max']:.1f} kg/m²"
        )
        val_imc = st.slider(
            "Ajuste do IMC (kg/m²):",
            min_value=float(b_imc['min']),
            max_value=float(b_imc['max']),
            value=float(padrao_imc),
            step=0.1,
            help="Eutrófico: 18.5 a 24.9 | Sobrepeso: 25 a 29.9 | Obesidade: >= 30 kg/m²."
        )
        st.caption(f"*Limites do Dataset:* Mínimo: **{b_imc['min']:.1f}** | Média: **{b_imc['mean']:.1f}** | Máximo: **{b_imc['max']:.1f} kg/m²**")

        st.write("")

        # 5. Hipertensão
        opcao_hipertensao = st.selectbox(
            "Possui Diagnóstico de Hipertensão Arterial?",
            options=["Não (0)", "Sim (1)"],
            index=padrao_hipertensao
        )
        val_hipertensao = 1 if "Sim" in opcao_hipertensao else 0

    st.markdown("---")

    # Inferência em Tempo Real com o Modelo Campeão
    st.subheader("Resultado da Avaliação Diagnóstica")

    dados_entrada = pd.DataFrame([{
        'blood_glucose_level': val_glicose,
        'hba1c_level': val_hba1c,
        'age': val_idade,
        'bmi': val_imc,
        'hypertension': val_hipertensao
    }])[features]

    dados_escalados = scaler.transform(dados_entrada)
    probabilidades = modelo.predict_proba(dados_escalados)[0]
    classe_predita = modelo.predict(dados_escalados)[0]
    prob_diabetes = probabilidades[1]
    prob_nao_diabetes = probabilidades[0]

    res_col1, res_col2 = st.columns([1.2, 1])

    with res_col1:
        if classe_predita == 1:
            st.markdown(f"""
            <div class="result-positive">
                <h2>Diagnóstico: POSITIVO PARA DIABETES</h2>
                <h3 style="margin-top: 5px;">Probabilidade Estimada de Diabetes: <b>{prob_diabetes*100:.1f}%</b></h3>
                <p>O perfil dos exames atinge os critérios de risco elevado para Diabetes Mellitus pelo modelo MLP.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-negative">
                <h2>Diagnóstico: NEGATIVO PARA DIABETES</h2>
                <h3 style="margin-top: 5px;">Probabilidade de Não-Diabetes: <b>{prob_nao_diabetes*100:.1f}%</b></h3>
                <p>O perfil dos exames encontra-se dentro dos parâmetros de normalidade/baixo risco.</p>
            </div>
            """, unsafe_allow_html=True)

    with res_col2:
        st.markdown("#### Nível de Risco Calculado pelo MLP")
        st.progress(float(prob_diabetes))
        
        col_p1, col_p2 = st.columns(2)
        col_p1.metric("Chance Não-Diabetes (Classe 0)", f"{prob_nao_diabetes*100:.1f}%")
        col_p2.metric("Chance Diabetes (Classe 1)", f"{prob_diabetes*100:.1f}%")

        st.markdown("""
        **Interpretação Clínica (Critérios ADA & SHAP):**
        * **Glicose $\ge 126$ mg/dL** ou **HbA1c $\ge 6.5\%$**: Indicadores decisivos para positivo.
        * **Glicose entre $100$ e $125$ mg/dL** ou **HbA1c entre $5.7$ e $6.4\%$**: Zona de atenção (Pré-diabetes).
        """)

