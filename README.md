# Reosarie ✨💬

*Reasô* means *to chitchat* in the dialect of the Austrian region of Vorarlberg. By suffixing the word with *-arie* we apply a common word formation pattern and transform the verb into a noun, meaning *the chitchat*. The goal of this repository is to foster speech translation for low-resource, non-standard dialects, making language technologies available for more diverse languages.

The work here is an extension of my Master's thesis project on [Swiss German speech translation](https://aclanthology.org/2025.iwslt-1.15/), aiming to
- Re-train models for Swiss German/Alemannic speech translation on data with more permissive licenses (for my thesis, many datasets do not allow publishing the trained models), so that they can be publicly shared
- Extend the models to other Alemannic dialects, specifically Vorarlbergisch
- Incorporate the models into a Telegram bot, offering easy transcription of Telegram voice messages
- [Later] Incorporate the models into an Android app that
    - performs on-device voice translation
    - offers an easy way for users to personalize their on-device models with continual learning by providing corrected transcripts of the transcripted audios and on-device re-training

## 📢 Updates
- 🎓📄 Our paper on Swiss German speech translation has been accepted for IWSLT 2025 and was presented at the conference in August 2025: [Swiss German Speech Translation and the Curse of Multidialectality](https://aclanthology.org/2025.iwslt-1.15/).
- 🇦🇹🇨🇭🇩🇪🇫🇷 The Swiss German speech translation models are being trained on [Modal](https://modal.com/), experimenting with different approaches and dataset compositions.
- 🤗 An initial Whisper adapter is available on [Hugging Face](https://huggingface.co/kuma-rtin/whisper_swissdial-spc). Improved models will be published soon.
- ✨💬 The Telegram bot is in development and its code is available in the [telegram](./telegram) folder. This is a work in progress: comprehensive tests, application observability, better post-processing etc. will be added soon.

## 🚀 Setup

To set up the Telegram bot locally, follow these steps:

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kuma-rtin/Reosarie
   cd telegram-dialect-bot
   ```

2. **Copy the environment variable templates**:
   ```bash
   cp .env.example .env
   cp telegram-bot/.env.example telegram-bot/.env
   cp transcription-service/.env.example transcription-service/.env
   ```

3. **Edit the `.env` files** to add your configuration, including Telegram Token from the [Telegram Bot Father](https://telegram.me/BotFather), API keys and model settings.

4. **Build and run the containers** using Docker Compose:
   ```bash
   docker-compose up --build
   ```

   or for development with auto-reload:
   ```bash
   docker-compose -f docker-compose.yml -f docker-compose.dev.yml up --build
   ```

## ✨💬 How to use the Bot:

Once the bot is running, you can interact with it on Telegram:

1. Start a conversation with your bot on Telegram.
2. Send `/start` to see the welcome message.
3. Send a voice message or audio file.
4. Wait for the transcription result.

## 📁 Project Structure

```plaintext
reosarie/
├── telegram/                       # Telegram bot implementation with Docker setup and Transcription service
│   ├── telegram-bot/               # Telegram bot service
│   ├── transcription-service/      # Transcription service
│   ├── whisper-server/             # Whisper server for transcription
│   └── data/                       # Data for the bot (e.g., dialect dictionary)
└── model_training/                 # Model training scripts
    └── fine_tune/                  # Fine-tuning scripts for Whisper with PEFT on Modal
```

## 📚 Dialect Datasets
The following datasets are used for training and evaluating the speech translation models:
- SwissDial: A collection of Swiss German dialects with Swiss German and Standard German transcriptions.
- Swiss Parliament Corpus: Audios of parliamentary sessions in Swiss German with transcriptions in Standard German.
- All Swiss German Dialects Test Set: A test set covering various Swiss German dialects for evaluating model performance.

There are many more dialect datasets for Swiss German (e.g., SDS-200, STT4SG-350). However, they have very restrictive licences that do not allow redistribution of trained models. Therefore, they are not used in this project.
