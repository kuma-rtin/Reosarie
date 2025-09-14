# Reosarie

*Reasô* means *to chitchat* in the dialect of the Austrian region of Vorarlberg. By suffixing the word with *-arie* we apply a common word formation pattern and transform the verb into a noun, meaning *the chitchat*. The goal of this repository is to foster speech translation for low-resource, non-standard dialects, making language technologies available for more diverse languages.

The work here is an extension of my Master's thesis project on [Swiss German speech translation](https://aclanthology.org/2025.iwslt-1.15/), aiming to
- Re-train models for Swiss German/Alemannic speech translation on data with more permissive licenses (for my thesis, many datasets do not allow publishing the trained models)
- Incorporate the models into a Telegram bot, offering easy transcription of Telegram voice messages
- Incorporate the models into an Android app that performs on-device voice translation
- Later, the app will offer an easy way for users to personalize their on-device models with continual learning by providing corrected transcripts of the transcripted audios and on-device re-training
