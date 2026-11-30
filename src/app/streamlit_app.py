import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="AI Opportunity Agent", page_icon="🎯", layout="wide")
st.title("🎯 AI Opportunity Agent")
st.caption("Analyse de CV, Matching intelligent, Skill Gap Analysis et Assistant IA")

tab_cv, tab_match, tab_chat = st.tabs(
    ["📄 Mon Profil (CV)", "🎯 Offres & Matching", "💬 Assistant Agent IA"]
)

with tab_cv:
    st.subheader("Importer votre CV (PDF, PNG, JPG, TXT)")
    uploaded_file = st.file_uploader(
        "Choisir un fichier CV",
        type=["pdf", "png", "jpg", "jpeg", "txt"],
    )
    if uploaded_file is not None and st.button("Analyser le CV", type="primary"):
        with st.spinner("Extraction et analyse du profil en cours..."):
            resp = requests.post(
                f"{API_URL}/cv/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                timeout=60,
            )
        if resp.ok:
            st.success("Profil extrait et sauvegardé !")
            st.json(resp.json())
        else:
            st.error(f"Erreur ({resp.status_code}) : {resp.text}")

def _render_match_results(results: list[dict]) -> None:
    if not results:
        st.info("Aucune offre enregistrée pour le moment.")
        return
    for res in results:
        with st.expander(f"{res['title']} ({res['company']}) — {res['score_percent']}%"):
            st.write(
                f"**Score sémantique :** {res['semantic_score']} | "
                f"**Score compétences :** {res['skill_match_score']}"
            )
            st.write("✅ **Compétences acquises :**", ", ".join(res["matched_skills"]) or "Aucune")
            st.write("❌ **Compétences manquantes :**", ", ".join(res["missing_skills"]) or "Aucune")
            for rec in res["recommendations"]:
                st.info(rec)


with tab_match:
    st.subheader("Importer des offres ou un catalogue (PDF, PNG, JPG, TXT)")
    upload_mode = st.radio(
        "Que souhaitez-vous importer ?",
        ["📄 Offre(s) individuelle(s)", "📚 Catalogue complet (PFE / Stages)"],
        horizontal=True,
    )

    if upload_mode == "📄 Offre(s) individuelle(s)":
        uploaded_offers = st.file_uploader(
            "Choisir un ou plusieurs fichiers d'offres",
            type=["pdf", "png", "jpg", "jpeg", "txt"],
            accept_multiple_files=True,
            key="offer_uploader",
        )
        if uploaded_offers and st.button("Analyser et enregistrer les offres", type="primary"):
            for offer_file in uploaded_offers:
                with st.spinner(f"Analyse de {offer_file.name} en cours..."):
                    resp = requests.post(
                        f"{API_URL}/offers/upload",
                        files={"file": (offer_file.name, offer_file.getvalue())},
                        timeout=60,
                    )
                if resp.ok:
                    st.success(f"Offre importée et indexée : {offer_file.name}")
                    st.json(resp.json())
                else:
                    st.error(f"Erreur sur {offer_file.name} ({resp.status_code}) : {resp.text}")
    else:
        uploaded_catalog = st.file_uploader(
            "Choisir un fichier catalogue (ex: Catalogue PFE PDF)",
            type=["pdf", "png", "jpg", "jpeg", "txt"],
            key="catalog_uploader",
        )
        top_k_catalog = st.slider(
            "Nombre de meilleurs sujets à afficher",
            min_value=1,
            max_value=15,
            value=5,
        )
        if uploaded_catalog and st.button(
            "Analyser le catalogue et recommander les meilleurs sujets 🚀",
            type="primary",
        ):
            with st.spinner("Extraction des sujets du catalogue et calcul du matching..."):
                resp = requests.post(
                    f"{API_URL}/offers/upload-catalog",
                    params={"top_k": top_k_catalog, "use_llm": False},
                    files={"file": (uploaded_catalog.name, uploaded_catalog.getvalue())},
                    timeout=180,
                )
            if resp.ok:
                data = resp.json()
                st.success(f"{data['total_extracted']} sujets extraits et indexés dans ChromaDB !")
                if data["top_matches"]:
                    st.subheader("🏆 Meilleurs sujets du catalogue pour votre profil")
                    _render_match_results(data["top_matches"])
                else:
                    st.warning(
                        "Importe d'abord ton CV dans l'onglet « Mon Profil (CV) » "
                        "pour voir le classement des meilleurs sujets."
                    )
                with st.expander(f"Voir tous les sujets extraits ({data['total_extracted']})"):
                    st.json(data["offers"])
            else:
                st.error(f"Erreur ({resp.status_code}) : {resp.text}")

    with st.expander("Ou saisir une offre manuellement"):
        with st.form("add_offer_form"):
            col1, col2 = st.columns(2)
            offer_id = col1.text_input("ID de l'offre", value="offer-1")
            title = col2.text_input("Intitulé du poste", value="Stage IA & Python")
            company = col1.text_input("Entreprise", value="AI Labs")
            contract = col2.text_input("Type de contrat", value="Stage")
            skills_raw = st.text_input(
                "Compétences requises (séparées par des virgules)",
                value="Python, Machine Learning, Docker",
            )
            description = st.text_area(
                "Description",
                value="Développement de modèles Machine Learning et d'API Python.",
            )
            submitted = st.form_submit_button("Enregistrer l'offre")

        if submitted:
            payload = {
                "id": offer_id.strip(),
                "title": title.strip(),
                "company": company.strip(),
                "contract_type": contract.strip(),
                "description": description.strip(),
                "required_skills": [s.strip() for s in skills_raw.split(",") if s.strip()],
            }
            resp = requests.post(f"{API_URL}/offers", json=payload, timeout=30)
            if resp.ok:
                st.success("Offre enregistrée et indexée dans ChromaDB !")
            else:
                st.error(resp.text)

    st.divider()
    if st.button("Lancer le Matching Intelligent 🚀", type="primary"):
        resp = requests.post(
            f"{API_URL}/match",
            json={"top_k": 5, "use_llm": False},
            timeout=30,
        )
        if resp.ok:
            _render_match_results(resp.json())
        else:
            st.error(resp.text)

with tab_chat:
    st.subheader("Discuter avec AI Opportunity Agent")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Posez une question sur votre profil ou les offres..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        resp = requests.post(
            f"{API_URL}/chat",
            json={"message": prompt, "thread_id": "streamlit-session"},
            timeout=60,
        )
        reply = resp.json()["reply"] if resp.ok else f"Erreur : {resp.text}"
        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)
