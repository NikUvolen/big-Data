from re import sub
from collections import Counter
import matplotlib.pyplot as plt
import spacy
from spacy.language import Language


class NLP:
    @staticmethod
    def load_text(file_path: str) -> str:
        print('-> Load text...', end=' ')
        with open(file_path, 'r', encoding='utf8') as file:
            text = file.read()
        text = sub(r'\s+-\s+', ' ', text)
        text = sub(r'-\s+', '', text)
        text = sub(r'\.{2,}', '.', text)
        text = sub(r'\s+', ' ', text)
        print(f'Text received. Length: {len(text)} characters.')
        return text

    @staticmethod
    def clean_and_tokinize_spacy(text: str, nlp_model: Language) -> tuple[list, list, list, list]:
        doc = nlp_model(text)
        tokens = [token.text.lower() for token in doc if token.is_alpha]
        lemmas = [token.lemma_.lower() for token in doc if token.is_alpha]
        tokens_without_stop = [token.text.lower() for token in doc 
                              if token.is_alpha and not token.is_stop]
        lemmas_without_stop = [token.lemma_.lower() for token in doc 
                              if token.is_alpha and not token.is_stop]
        
        return tokens, lemmas, tokens_without_stop, lemmas_without_stop
        
    @staticmethod
    def get_types(words_list: list) -> list:
        return list(set(words_list))
    
    @staticmethod
    def calculate_sentence_lengths(text: str, nlp_model) -> dict:
        print('-> Calculating sentence statistics...', end=' ')
        
        doc = nlp_model(text)
        valid_sentences = []
        sentence_lengths = []
        
        for sent in doc.sents:
            words = [token.text for token in sent if token.is_alpha]
            if words:
                valid_sentences.append(sent)
                sentence_lengths.append(len(words))
        
        if not valid_sentences:
            print("No sentences with words found!")
            return {}
        
        total_sentences = len(valid_sentences)
        total_words_in_sentences = sum(sentence_lengths)
        avg_sentence_length = total_words_in_sentences / total_sentences
        
        min_length = min(sentence_lengths)
        max_length = max(sentence_lengths)
        min_sentence_idx = sentence_lengths.index(min_length)
        max_sentence_idx = sentence_lengths.index(max_length)
        
        min_sentence_text = str(valid_sentences[min_sentence_idx]).strip()
        max_sentence_text = str(valid_sentences[max_sentence_idx]).strip()
        
        if len(min_sentence_text) > 150:
            min_sentence_text = min_sentence_text[:147] + '...'
        if len(max_sentence_text) > 150:
            max_sentence_text = max_sentence_text[:147] + '...'
        
        stats = {
            'total_sentences': total_sentences,
            'total_words_in_sentences': total_words_in_sentences,
            'avg_sentence_length': avg_sentence_length,
            'sentence_lengths': sentence_lengths,
            'min_sentence_length': min_length,
            'max_sentence_length': max_length,
            'min_sentence_example': min_sentence_text,
            'max_sentence_example': max_sentence_text,
            'sentences': valid_sentences
        }
        
        print('OK')
        return stats
    
    @staticmethod
    def frequency_analysis(tokens: list, lemmas: list, 
                          tokens_no_stop: list, lemmas_no_stop: list) -> dict:
        """Провести частотный анализ и проверку закона Ципфа"""
        print('-> Frequency analysis and Zipf\'s law check...', end=' ')
        
        # 1. Создаем частотные словари
        freq_tokens = Counter(tokens)
        freq_lemmas = Counter(lemmas)
        freq_tokens_no_stop = Counter(tokens_no_stop)
        freq_lemmas_no_stop = Counter(lemmas_no_stop)
        
        # 2. Получаем 20 самых частотных слов (после удаления стоп-слов)
        top_20_tokens = freq_tokens_no_stop.most_common(20)
        top_20_lemmas = freq_lemmas_no_stop.most_common(20)
        
        # 3. Подготавливаем данные для закона Ципфа
        # Берем топ-100 самых частых слов для анализа
        zipf_tokens = freq_tokens_no_stop.most_common(100)
        zipf_lemmas = freq_lemmas_no_stop.most_common(100)
        
        # Создаем данные для графика Ципфа
        zipf_data_tokens = {
            'ranks': list(range(1, len(zipf_tokens) + 1)),
            'frequencies': [freq for _, freq in zipf_tokens],
            'words': [word for word, _ in zipf_tokens]
        }
        
        zipf_data_lemmas = {
            'ranks': list(range(1, len(zipf_lemmas) + 1)),
            'frequencies': [freq for _, freq in zipf_lemmas],
            'words': [word for word, _ in zipf_lemmas]
        }
        
        # 4. Рассчитываем теоретические частоты по закону Ципфа
        # Закон Ципфа: frequency ≈ C / rank
        if zipf_data_tokens['frequencies']:
            C = zipf_data_tokens['frequencies'][0]  # Частота самого частого слова
            zipf_data_tokens['zipf_frequencies'] = [C / r for r in zipf_data_tokens['ranks']]
        
        if zipf_data_lemmas['frequencies']:
            C = zipf_data_lemmas['frequencies'][0]
            zipf_data_lemmas['zipf_frequencies'] = [C / r for r in zipf_data_lemmas['ranks']]
        
        result = {
            'freq_tokens': freq_tokens,
            'freq_lemmas': freq_lemmas,
            'freq_tokens_no_stop': freq_tokens_no_stop,
            'freq_lemmas_no_stop': freq_lemmas_no_stop,
            'top_20_tokens': top_20_tokens,
            'top_20_lemmas': top_20_lemmas,
            'zipf_tokens': zipf_data_tokens,
            'zipf_lemmas': zipf_data_lemmas
        }
        
        print('OK')
        return result
    
    @staticmethod
    def visualize_frequency_analysis(freq_data: dict):
        """Визуализация результатов частотного анализа"""
        
        # 1. Гистограмма 20 самых частотных слов (после удаления стоп-слов)
        plt.figure(figsize=(15, 10))
        
        # График 1: 20 самых частотных токенов
        plt.subplot(2, 2, 1)
        top_words = [word for word, _ in freq_data['top_20_tokens']]
        top_freqs = [freq for _, freq in freq_data['top_20_tokens']]
        
        bars = plt.barh(range(len(top_words)), top_freqs, color='skyblue')
        plt.yticks(range(len(top_words)), top_words)
        plt.xlabel('Частота')
        plt.title('20 самых частотных слов (без стоп-слов)')
        plt.gca().invert_yaxis()  # Самые частотные сверху
        
        # Добавляем значения на столбцы
        for i, (bar, freq) in enumerate(zip(bars, top_freqs)):
            plt.text(freq + max(top_freqs)*0.01, bar.get_y() + bar.get_height()/2, 
                    str(freq), va='center')
        
        # График 2: 20 самых частотных лемм
        plt.subplot(2, 2, 2)
        top_lemmas = [word for word, _ in freq_data['top_20_lemmas']]
        top_lemma_freqs = [freq for _, freq in freq_data['top_20_lemmas']]
        
        bars = plt.barh(range(len(top_lemmas)), top_lemma_freqs, color='lightgreen')
        plt.yticks(range(len(top_lemmas)), top_lemmas)
        plt.xlabel('Частота')
        plt.title('20 самых частотных лемм (без стоп-слов)')
        plt.gca().invert_yaxis()
        
        for i, (bar, freq) in enumerate(zip(bars, top_lemma_freqs)):
            plt.text(freq + max(top_lemma_freqs)*0.01, bar.get_y() + bar.get_height()/2, 
                    str(freq), va='center')
        
        # 3. Проверка закона Ципфа (токены)
        plt.subplot(2, 2, 3)
        if 'zipf_frequencies' in freq_data['zipf_tokens']:
            ranks = freq_data['zipf_tokens']['ranks']
            actual_freq = freq_data['zipf_tokens']['frequencies']
            zipf_freq = freq_data['zipf_tokens']['zipf_frequencies']
            
            plt.loglog(ranks, actual_freq, 'bo-', label='Фактические частоты', alpha=0.7)
            plt.loglog(ranks, zipf_freq, 'r--', label='Теоретическая кривая Ципфа', linewidth=2)
            plt.xlabel('Ранг (логарифмическая шкала)')
            plt.ylabel('Частота (логарифмическая шкала)')
            plt.title('Закон Ципфа для токенов')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 4. Проверка закона Ципфа (леммы)
        plt.subplot(2, 2, 4)
        if 'zipf_frequencies' in freq_data['zipf_lemmas']:
            ranks = freq_data['zipf_lemmas']['ranks']
            actual_freq = freq_data['zipf_lemmas']['frequencies']
            zipf_freq = freq_data['zipf_lemmas']['zipf_frequencies']
            
            plt.loglog(ranks, actual_freq, 'go-', label='Фактические частоты', alpha=0.7)
            plt.loglog(ranks, zipf_freq, 'r--', label='Теоретическая кривая Ципфа', linewidth=2)
            plt.xlabel('Ранг (логарифмическая шкала)')
            plt.ylabel('Частота (логарифмическая шкала)')
            plt.title('Закон Ципфа для лемм')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 5. Дополнительный график: распределение частот
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        all_freqs = list(freq_data['freq_tokens_no_stop'].values())
        plt.hist(all_freqs, bins=50, edgecolor='black', alpha=0.7)
        plt.xlabel('Частота слова')
        plt.ylabel('Количество слов')
        plt.title('Распределение частот слов')
        plt.grid(alpha=0.3)
        
        plt.subplot(1, 2, 2)
        # Логарифмический график частот
        sorted_freqs = sorted(all_freqs, reverse=True)
        plt.loglog(range(1, len(sorted_freqs) + 1), sorted_freqs, 'b-', alpha=0.7)
        plt.xlabel('Ранг')
        plt.ylabel('Частота')
        plt.title('Ранговое распределение частот (логарифмический)')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

    @staticmethod
    def analyze_without_proper_nouns(text: str, nlp_model) -> dict:
        """Анализ без учета имен собственных"""
        print('-> Анализ без имен собственных...', end=' ')
        
        doc = nlp_model(text)
        
        # Только обычные слова (не имена собственные, не стоп-слова)
        ordinary_words = [
            token.lemma_.lower() for token in doc 
            if (token.is_alpha and 
                not token.is_stop and 
                token.pos_ != 'PROPN' and  # Исключаем имена собственные
                len(token.text) > 2)       # Исключаем короткие слова
        ]
        
        # Частотный анализ
        freq_ordinary = Counter(ordinary_words)
        top_20_ordinary = freq_ordinary.most_common(20)
        
        # Анализ закона Ципфа для обычных слов
        zipf_ordinary = freq_ordinary.most_common(100)
        
        if zipf_ordinary:
            zipf_data_ordinary = {
                'ranks': list(range(1, len(zipf_ordinary) + 1)),
                'frequencies': [freq for _, freq in zipf_ordinary],
                'words': [word for word, _ in zipf_ordinary],
                'zipf_frequencies': [zipf_ordinary[0][1] / r for r in range(1, len(zipf_ordinary) + 1)]
            }
        else:
            zipf_data_ordinary = {}
        
        result = {
            'total_words': len(ordinary_words),
            'total_types': len(set(ordinary_words)),
            'freq_dict': freq_ordinary,
            'top_20': top_20_ordinary,
            'zipf_data': zipf_data_ordinary
        }
        
        print('OK')
        return result
    
try:
    nlp = spacy.load('ru_core_news_sm')
except Exception:
    print('Russian model spaCy not found\nInstall: python -m spacy download ru_core_news_sm')
    exit(1)

text = NLP.load_text('lab1/CVIDETELI-KRYSOLOVA.txt')
tokens, lemmas, tokens_no_stop, lemmas_no_stop = NLP.clean_and_tokinize_spacy(text, nlp)

types = NLP.get_types(tokens)
types_lemmas = NLP.get_types(lemmas)
types_no_stop = NLP.get_types(tokens_no_stop)
types_lemmas_no_stop = NLP.get_types(lemmas_no_stop)

sentence_stats = NLP.calculate_sentence_lengths(text, nlp)

freq_data = NLP.frequency_analysis(tokens, lemmas, tokens_no_stop, lemmas_no_stop)

print('\n' + '='*50)
print('РЕЗУЛЬТАТЫ ОБРАБОТКИ ТЕКСТА')
print('='*50)

ordinary_analysis = NLP.analyze_without_proper_nouns(text, nlp)
print(f"\n--- Анализ обычных слов (без имен собственных) ---")
print(f"Всего обычных слов: {ordinary_analysis['total_words']:,}")
print(f"Уникальных обычных слов: {ordinary_analysis['total_types']:,}")

print("\nТоп-20 обычных слов:")
for i, (word, freq) in enumerate(ordinary_analysis['top_20'], 1):
    print(f"{i:2}. {word:15} - {freq:6} раз")

print('\n--- Основная статистика ---')
print(f'Токены (все слова): {len(tokens):,}')
print(f'Типы (уникальные слова): {len(types):,}')
print(f'Леммы (все): {len(lemmas):,}')
print(f'Типы лемм (уникальные леммы): {len(types_lemmas):,}')
print(f'Токены без стоп-слов: {len(tokens_no_stop):,}')
print(f'Типы без стоп-слов: {len(types_no_stop):,}')
print(f'Леммы без стоп-слов: {len(lemmas_no_stop):,}')
print(f'Типы лемм без стоп-слов: {len(types_lemmas_no_stop):,}')

print('\n--- Статистика предложений ---')
if sentence_stats:
    print(f'Всего предложений (со словами): {sentence_stats['total_sentences']:,}')
    print(f'Всего слов в предложениях: {sentence_stats['total_words_in_sentences']:,}')
    print(f'Средняя длина предложения: {sentence_stats['avg_sentence_length']:.1f} слов')
    print(f'Самое короткое предложение: {sentence_stats['min_sentence_length']} слов')
    print(f'Самое длинное предложение: {sentence_stats['max_sentence_length']} слов')
    
    print(f'\nПример самого короткого предложения:')
    print(f'\"{sentence_stats["min_sentence_example"]}\"')
    
    print(f"\nПример самого длинного предложения:")
    print(f'\"{sentence_stats["max_sentence_example"]}\"')

print("\n--- Топ-20 самых частотных слов (без стоп-слов) ---")
print("Слова (токены):")
for i, (word, freq) in enumerate(freq_data['top_20_tokens'], 1):
    print(f"{i:2}. {word:15} - {freq:6} раз")

print("\nЛеммы:")
for i, (lemma, freq) in enumerate(freq_data['top_20_lemmas'], 1):
    print(f"{i:2}. {lemma:15} - {freq:6} раз")

print("\n--- Анализ закона Ципфа ---")

if 'zipf_frequencies' in freq_data['zipf_tokens']:
    # Сравниваем фактические и теоретические частоты для топ-10 слов
    print("\nСравнение с законом Ципфа (топ-10 слов):")
    print("Ранг | Слово           | Факт. частота | Теор. частота | Отклонение")
    print("-"*65)
    
    for i in range(min(10, len(freq_data['zipf_tokens']['words']))):
        word = freq_data['zipf_tokens']['words'][i]
        actual = freq_data['zipf_tokens']['frequencies'][i]
        theoretical = freq_data['zipf_tokens']['zipf_frequencies'][i]
        deviation = abs(actual - theoretical) / theoretical * 100
        
        print(f"{i+1:4} | {word:15} | {actual:12} | {theoretical:12.1f} | {deviation:8.1f}%")
    
    # Общая оценка соответствия
    print(f"\nВывод: {'Соблюдается' if deviation < 50 else 'Не соблюдается'} закон Ципфа")
    print("(Отклонение < 50% считается приемлемым)")

print('\n' + '='*50)

print("\nГенерируем графики...")
NLP.visualize_frequency_analysis(freq_data)

# Дополнительно: сохраняем результаты в файл
print("\n-> Сохранение результатов в файл...")
with open('lab1/frequency_analysis_results.txt', 'w', encoding='utf-8') as f:
    f.write("РЕЗУЛЬТАТЫ ЧАСТОТНОГО АНАЛИЗА\n")
    f.write("="*50 + "\n\n")
    
    f.write("ТОП-20 САМЫХ ЧАСТОТНЫХ СЛОВ (без стоп-слов):\n")
    f.write("-"*40 + "\n")
    for i, (word, freq) in enumerate(freq_data['top_20_tokens'], 1):
        f.write(f"{i:2}. {word:20} - {freq:6}\n")
    
    f.write("\nТОП-20 САМЫХ ЧАСТОТНЫХ ЛЕММ (без стоп-слов):\n")
    f.write("-"*40 + "\n")
    for i, (lemma, freq) in enumerate(freq_data['top_20_lemmas'], 1):
        f.write(f"{i:2}. {lemma:20} - {freq:6}\n")
    
    f.write("\nАНАЛИЗ ЗАКОНА ЦИПФА:\n")
    f.write("-"*40 + "\n")
    if 'zipf_frequencies' in freq_data['zipf_tokens']:
        for i in range(min(10, len(freq_data['zipf_tokens']['words']))):
            word = freq_data['zipf_tokens']['words'][i]
            actual = freq_data['zipf_tokens']['frequencies'][i]
            theoretical = freq_data['zipf_tokens']['zipf_frequencies'][i]
            deviation = abs(actual - theoretical) / theoretical * 100
            f.write(f"Ранг {i+1}: {word} - факт: {actual}, теор: {theoretical:.1f}, отклон: {deviation:.1f}%\n")

print("Анализ завершен! Результаты сохранены в 'lab1/frequency_analysis_results.txt'")


