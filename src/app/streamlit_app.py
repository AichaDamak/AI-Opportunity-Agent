import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="AI Opportunity Agent", page_icon="🎯", layout="wide")
st.title("🎯 AI Opportunity Agent")
st.caption("Analyse de CV, Matching intelligent, Skill Gap Analysis et Assistant IA")


def _render_candidate_profile(profile: dict) -> None:
    st.markdown(f"### 👤 {profile.get('name') or 'Profil Candidat'}")
    contact_parts = [
        part
        for part in [profile.get("email"), profile.get("phone"), profile.get("location")]
        if part and str(part).strip()
    ]
    if contact_parts:
        st.caption(" | ".join(contact_parts))

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**💻 Compétences techniques**")
        tech = [str(s) for s in (profile.get("technical_skills") or []) if s]
        st.write(", ".join(tech) if tech else "Aucune renseignée")

        st.markdown("**🏅 Certifications**")
        certs_raw = profile.get("certifications") or []
        certs_fmt = []
        for cert in certs_raw:
            if isinstance(cert, dict):
                name = cert.get("name", "")
                issuer = cert.get("issuer", "")
                if name:
                    certs_fmt.append(f"{name} ({issuer})" if issuer else name)
            elif cert:
                certs_fmt.append(str(cert))
        st.write(", ".join(certs_fmt) if certs_fmt else "Aucune renseignée")

    with col2:
        st.markdown("**🤝 Soft skills**")
        soft = [str(s) for s in (profile.get("soft_skills") or []) if s]
        st.write(", ".join(soft) if soft else "Aucun renseigné")

        st.markdown("**🌍 Langues**")
        langs_raw = profile.get("languages") or []
        langs_fmt = []
        for lang in langs_raw:
            if isinstance(lang, dict):
                name = lang.get("name", "")
                level = lang.get("level", "")
                if name:
                    langs_fmt.append(f"{name} ({level})" if level else name)
            elif lang:
                langs_fmt.append(str(lang))
        st.write(", ".join(langs_fmt) if langs_fmt else "Aucune renseignée")

    if profile.get("education"):
        st.markdown("**🎓 Formation**")
        for edu in profile["education"]:
            degree = edu.get("degree") or "Formation"
            specialty = edu.get("specialty") or ""
            inst = edu.get("institution") or ""
            dates = " - ".join(p for p in [edu.get("start_date"), edu.get("end_date")] if p)
            title = f"{degree} — {specialty}" if specialty else degree
            details = " | ".join(p for p in [inst, dates] if p)
            st.write(f"- **{title}**" + (f" ({details})" if details else ""))

    if profile.get("experience"):
        st.markdown("**💼 Expériences**")
        for exp in profile["experience"]:
            position = exp.get("position") or exp.get("role") or "Poste"
            company = exp.get("company") or ""
            duration = exp.get("duration") or ""
            header = f"**{position}**" + (f" — {company}" if company else "") + (f" ({duration})" if duration else "")
            st.write(f"- {header}")
            if exp.get("description"):
                st.caption(exp["description"])
            if exp.get("technologies"):
                st.caption("Technologies : " + ", ".join(str(t) for t in exp["technologies"]))

    if profile.get("projects"):
        st.markdown("**🚀 Projets**")
        for proj in profile["projects"]:
            name = proj.get("name") or "Projet"
            role = proj.get("role") or ""
            techs = ", ".join(str(t) for t in (proj.get("technologies") or []))
            extra = " | ".join(p for p in [role, techs] if p)
            st.write(f"- **{name}**" + (f" ({extra})" if extra else ""))
            if proj.get("description"):
                st.caption(proj["description"])

    with st.expander("🔧 Voir les données brutes (JSON)"):
        st.json(profile)


def _render_offer_card(offer: dict) -> None:
    title = offer.get("title") or "Offre sans titre"
    company = offer.get("company") or "Entreprise non précisée"
    contract = offer.get("contract_type") or ""
    header = f"{title} — {company}" + (f" ({contract})" if contract else "")

    with st.expander(header):
        if offer.get("location"):
            st.write(f"📍 **Lieu :** {offer['location']}")
        if offer.get("description"):
            st.write(offer["description"])
        req = offer.get("required_skills") or []
        pref = offer.get("preferred_skills") or []
        st.write("✅ **Compétences requises :**", ", ".join(req) if req else "Non précisées")
        if pref:
            st.write("⭐ **Compétences souhaitées :**", ", ".join(pref))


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
        else:
            st.error(f"Erreur ({resp.status_code}) : {resp.text}")

    st.divider()
    try:
        profile_resp = requests.get(f"{API_URL}/profile", timeout=10)
        if profile_resp.ok:
            _render_candidate_profile(profile_resp.json())
        elif profile_resp.status_code == 404:
            st.info("Aucun CV analysé pour le moment. Importe ton CV ci-dessus pour commencer.")
    except requests.RequestException:
        st.warning("API FastAPI non joignable pour récupérer le profil.")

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
                    _render_offer_card(resp.json())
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
                st.subheader(f"📋 Tous les sujets extraits ({data['total_extracted']})")
                for offer in data["offers"]:
                    _render_offer_card(offer)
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

    try:
        offers_resp = requests.get(f"{API_URL}/offers", timeout=10)
        if offers_resp.ok and offers_resp.json():
            saved_offers = offers_resp.json()
            st.subheader(f"📚 Offres enregistrées ({len(saved_offers)})")
            for offer in saved_offers:
                _render_offer_card(offer)
    except requests.RequestException:
        pass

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
