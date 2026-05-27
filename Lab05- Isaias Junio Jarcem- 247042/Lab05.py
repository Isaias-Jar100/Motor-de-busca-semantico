from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import spacy
from negspacy.negation import Negex  # noqa: F401 - registra o componente "negex" no spaCy.
from sentence_transformers import SentenceTransformer
from spacy.language import Language
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc, Span
from spacy.util import filter_spans
import re


class DataLoader:
    """
    Responsabilidade:
        Carregar os casos clínicos a partir do CSV real do livro de Richard Cabot.

    Estratégia:
        - O CSV real possui apenas uma coluna ("case") com o texto completo.
        - Usamos expressões regulares para separar a "Descrição" do "Diagnóstico",
          garantindo que o gabarito (diagnóstico) não vaze para o motor de busca vetorial.
    """

    def load_cases(self, file_path: str) -> List[Dict[str, Any]]:
        cases: List[Dict[str, Any]] = []

        with open(file_path, mode="r", encoding="utf-8", newline="") as csv_file:
            # Lemos o CSV de forma genérica
            reader = csv.reader(csv_file)
            
            # Pula a primeira linha se for o cabeçalho "case"
            first_row = next(reader, None)
            if first_row and first_row[0].lower() != "case" and "CASE 1" in first_row[0]:
                # Se a primeira linha já for o primeiro caso, voltamos o ponteiro
                csv_file.seek(0)

            for idx, row in enumerate(reader):
                if not row:
                    continue
                
                # Todo o texto do caso está na primeira coluna
                raw_text = row[0].strip()
                if not raw_text or raw_text.lower() == "case":
                    continue

                # 1. Extrair o ID do Caso (Ex: "CASE 1" -> "1")
                case_id = str(idx + 1)
                match_id = re.search(r"^CASE\s+(\d+)", raw_text, flags=re.IGNORECASE)
                if match_id:
                    case_id = match_id.group(1)

                # 2. Separar a Descrição do Diagnóstico (Evitar Data Leakage)
                # No livro, a resposta costuma vir no final, após a palavra "Diagnosis" ou
                # erros de OCR comuns como "Diagno»s"
                split_regex = re.compile(r"(?i)(?:7\.\s*)?(?:Diagnosis|Diagno»s|Prognosis)[\s:?]+")
                parts = split_regex.split(raw_text, maxsplit=1)

                if len(parts) > 1:
                    description = parts[0].strip()
                    diagnosis = "Diagnosis: " + parts[1].strip()
                else:
                    # Se não encontrar a quebra clara, assume tudo como descrição
                    description = raw_text.strip()
                    diagnosis = "Diagnóstico não identificado separadamente."

                # Limpa a string "CASE X" do início da descrição
                description = re.sub(r"^CASE\s+\d+\s*", "", description, flags=re.IGNORECASE).strip()

                cases.append({
                    "id": case_id,
                    "description": description,
                    "diagnosis": diagnosis,
                })

        return cases

class SemanticIndexer:
    """
    Responsabilidade:
        Resolver variações lexicais e sinônimos aproximados usando dense embeddings.

    Estratégia:
        - Codifica as descrições com sentence-transformers.
        - Normaliza os vetores.
        - Usa produto interno entre vetores normalizados, equivalente à similaridade
          de cosseno.
        - Mantém o índice em memória usando NumPy puro.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

        self.cases: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None

    def build_index(self, cases: List[Dict[str, Any]]) -> None:
        if not cases:
            raise ValueError("A lista de casos está vazia.")

        self.cases = cases

        # Data leakage prevention:
        # apenas a descrição entra no embedding; diagnóstico não entra na busca.
        descriptions = [case["description"] for case in cases]

        embeddings = self.model.encode(
            descriptions,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        self.embeddings = np.asarray(embeddings, dtype=np.float32)

    def retrieve_candidates(self, query: str, top_n: int = 15) -> List[Dict[str, Any]]:
        if self.embeddings is None:
            raise RuntimeError("Índice ainda não foi construído. Chame build_index().")

        if not query.strip():
            raise ValueError("A query não pode estar vazia.")

        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        query_vector = np.asarray(query_embedding, dtype=np.float32)

        # Como os vetores foram normalizados, dot product = cosine similarity.
        scores = self.embeddings @ query_vector

        top_n = min(top_n, len(self.cases))
        ranked_indices = np.argsort(scores)[::-1][:top_n]

        candidates: List[Dict[str, Any]] = []

        for index in ranked_indices:
            candidate = dict(self.cases[int(index)])
            candidate["score"] = float(scores[int(index)])
            candidates.append(candidate)

        return candidates


class ContextAnalyzer:
    """
    Responsabilidade:
        Detectar se os termos buscados aparecem em contexto negado.

    Estratégia:
        - Usa spaCy para processar o texto.
        - Cria spans/entidades temporárias para os termos da query, porque sintomas
          como 'fever' nem sempre são reconhecidos como entidades pelo NER padrão.
        - Executa negspaCy/NegEx sobre esses spans.
        - Usa um fallback simples baseado em dependência/janela local para cobrir
          casos óbvios como 'no fever' e 'denies fever'.
    """

    def __init__(self, spacy_model: str = "en_core_web_sm") -> None:
        try:
            self.nlp: Language = spacy.load(spacy_model)
        except OSError:
            # Fallback para ambientes onde o modelo não foi baixado.
            # Em produção, prefira instalar: python -m spacy download en_core_web_sm
            self.nlp = spacy.blank("en")
            self.nlp.add_pipe("sentencizer")

        if (
            "parser" not in self.nlp.pipe_names
            and "senter" not in self.nlp.pipe_names
            and "sentencizer" not in self.nlp.pipe_names
        ):
            self.nlp.add_pipe("sentencizer")

        if "negex" not in self.nlp.pipe_names:
            self.nlp.add_pipe(
                "negex",
                last=True,
                config={
                    "ent_types": ["QUERY_TERM"],
                    "chunk_prefix": ["no"],
                },
            )

    def validate_negation(self, query_terms: List[str], text: str) -> bool:
        """
        Retorna:
            True  -> texto válido; não há evidência de que o termo buscado esteja negado.
            False -> texto inválido; o termo aparece apenas em contexto negado.

        Exemplo:
            query_terms = ["fever"]
            text = "The patient presented no fever."
            retorno = False
        """
        clean_terms = sorted(
            {term.strip().lower() for term in query_terms if term.strip()},
            key=len,
            reverse=True,
        )

        if not clean_terms:
            return True

        # Desabilita o negex temporariamente, pois primeiro precisamos criar
        # entidades QUERY_TERM. Depois chamamos o negex manualmente.
        pipes_to_disable = ["negex"] if "negex" in self.nlp.pipe_names else []

        with self.nlp.select_pipes(disable=pipes_to_disable):
            doc = self.nlp(text)

        query_spans = self._create_query_spans(doc, clean_terms)

        if not query_spans:
            # Se o candidato veio por similaridade semântica mas não contém
            # literalmente nenhum termo/sinônimo rastreável, não filtramos.
            return True

        doc.ents = filter_spans(list(doc.ents) + query_spans)

        if "negex" in self.nlp.pipe_names:
            negex = self.nlp.get_pipe("negex")
            doc = negex(doc)

        query_entities = [
            ent for ent in doc.ents if ent.label_ == "QUERY_TERM"
        ]

        if not query_entities:
            return True

        # Se houver pelo menos uma menção positiva do termo, mantemos o candidato.
        # Exemplo: "No fever initially, but fever developed later." deve passar.
        for ent in query_entities:
            negated_by_negex = bool(getattr(ent._, "negex", False))
            negated_by_dependency = self._has_dependency_negation(ent)

            if not negated_by_negex and not negated_by_dependency:
                return True

        # Todas as menções detectadas estão negadas.
        return False

    def _create_query_spans(self, doc: Doc, query_terms: List[str]) -> List[Span]:
        matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")

        for index, term in enumerate(query_terms):
            pattern = self.nlp.make_doc(term)
            if len(pattern) > 0:
                matcher.add(f"QUERY_TERM_{index}", [pattern])

        matches = matcher(doc)

        spans = [
            Span(doc, start, end, label="QUERY_TERM")
            for _, start, end in matches
        ]

        return filter_spans(spans)

    def _has_dependency_negation(self, span: Span) -> bool:
        """
        Fallback simples para negações sintáticas evidentes.

        O negspaCy é a fonte principal. Este método apenas cobre casos simples
        quando o modelo spaCy não possui um parser completo ou quando o padrão
        é muito direto, como:
            - no fever
            - not febrile
            - denies fever
            - without fever
        """
        negation_tokens = {
            "no",
            "not",
            "never",
            "without",
            "denies",
            "deny",
            "denied",
            "negative",
            "free",
        }

        root = span.root

        # Dependência direta: "not febrile".
        for child in root.children:
            if child.dep_ == "neg" or child.lower_ in negation_tokens:
                return True

        # Verbo governante: "denies fever".
        if root.head.lower_ in {"deny", "denies", "denied"}:
            return True

        # Janela local anterior: "no evidence of fever", "without fever".
        start = max(0, span.start - 5)
        preceding_tokens = [token.lower_ for token in span.doc[start:span.start]]

        if preceding_tokens[-2:] == ["not", "only"]:
            return False

        return any(token in negation_tokens for token in preceding_tokens)


class SearchEngine:
    """
    Responsabilidade:
        Orquestrar o pipeline Retrieve and Re-rank/Filter.

    Fluxo:
        1. Recupera 15 candidatos semanticamente próximos.
        2. Extrai termos principais da query.
        3. Expande alguns sintomas comuns para sinônimos clínicos.
        4. Remove candidatos em que o sintoma aparece negado.
        5. Retorna top_k candidatos restantes por score vetorial.
    """

    CLINICAL_SYNONYMS: Dict[str, List[str]] = {
        "fever": ["febrile", "high temperature", "pyrexia", "temperature"],
        "cough": ["coughing"],
        "dyspnea": ["shortness of breath", "breathlessness"],
        "chest pain": ["thoracic pain"],
        "headache": ["cephalalgia"],
        "nausea": ["sick to stomach"],
        "vomiting": ["emesis"],
    }

    GENERIC_QUERY_TERMS: Set[str] = {
        "patient",
        "case",
        "man",
        "woman",
        "male",
        "female",
        "person",
        "history",
        "symptom",
        "disease",
        "condition",
        "clinical",
    }

    def __init__(self, indexer: SemanticIndexer, analyzer: ContextAnalyzer) -> None:
        self.indexer = indexer
        self.analyzer = analyzer

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        candidates = self.indexer.retrieve_candidates(query, top_n=15)
        query_terms = self._extract_query_terms(query)

        filtered_candidates: List[Dict[str, Any]] = []

        for candidate in candidates:
            is_valid = self.analyzer.validate_negation(
                query_terms=query_terms,
                text=candidate["description"],
            )

            if is_valid:
                filtered_candidates.append(candidate)

            if len(filtered_candidates) >= top_k:
                break

        return filtered_candidates

    def _extract_query_terms(self, query: str) -> List[str]:
        """
        Extrai substantivos/adjetivos relevantes da consulta e expande sintomas
        comuns para sinônimos, ajudando o ContextAnalyzer a detectar negação em:
            fever -> febrile, high temperature, pyrexia
        """
        raw_terms: List[str] = []

        pipes_to_disable = ["negex"] if "negex" in self.analyzer.nlp.pipe_names else []

        with self.analyzer.nlp.select_pipes(disable=pipes_to_disable):
            doc = self.analyzer.nlp(query)

        query_lower = query.lower()

        # Captura frases multiword conhecidas diretamente na query.
        for canonical, synonyms in self.CLINICAL_SYNONYMS.items():
            for phrase in [canonical] + synonyms:
                if " " in phrase and phrase in query_lower:
                    raw_terms.append(canonical)

        # Captura tokens relevantes.
        for token in doc:
            token_text = token.text.lower()
            lemma = token.lemma_.lower() if token.lemma_ else token_text

            if not token.is_alpha:
                continue

            if token.is_stop:
                continue

            if lemma in self.GENERIC_QUERY_TERMS:
                continue

            # Se o modelo tem POS tagging, priorizamos substantivos/adjetivos.
            if token.pos_ in {"NOUN", "PROPN", "ADJ"}:
                raw_terms.append(lemma)
                continue

            # Fallback para modelos sem POS tagger ou termos clínicos conhecidos.
            if lemma in self.CLINICAL_SYNONYMS:
                raw_terms.append(lemma)

        if not raw_terms:
            raw_terms = [
                token.text.lower()
                for token in doc
                if token.is_alpha
                and not token.is_stop
                and token.text.lower() not in self.GENERIC_QUERY_TERMS
            ]

        expanded_terms = self._expand_terms(raw_terms)

        return expanded_terms

    def _expand_terms(self, terms: List[str]) -> List[str]:
        expanded: List[str] = []
        reverse_map: Dict[str, str] = {}

        for canonical, synonyms in self.CLINICAL_SYNONYMS.items():
            for synonym in synonyms:
                reverse_map[synonym] = canonical

        for term in terms:
            canonical = reverse_map.get(term, term)

            expanded.append(canonical)

            if canonical in self.CLINICAL_SYNONYMS:
                expanded.extend(self.CLINICAL_SYNONYMS[canonical])

        # Remove duplicatas preservando a ordem.
        seen: Set[str] = set()
        unique_terms: List[str] = []

        for term in expanded:
            if term not in seen:
                seen.add(term)
                unique_terms.append(term)

        return unique_terms


if __name__ == "__main__":
    # 1. Aponte para o caminho do seu arquivo CSV real
    csv_path = "/home/jar100/Documentos/Desenvolvimento/MC750/Lab05/case-teaching-cabot.csv"
    
    # 2. Carrega os dados reais
    loader = DataLoader()
    cases = loader.load_cases(csv_path)

    # 3. Cria o índice (pode demorar alguns segundos na primeira vez)
    indexer = SemanticIndexer(model_name="all-MiniLM-L6-v2")
    indexer.build_index(cases)

    # 4. Inicia o analisador e o motor de busca
    analyzer = ContextAnalyzer(spacy_model="en_core_web_sm")
    engine = SearchEngine(indexer=indexer, analyzer=analyzer)

    # 5. Faça sua busca real!
    query = "patient with fever and infection"
    
    print("\n=== Resultados Finais Reais ===")
    results = engine.search(query, top_k=5)

    for result in results:
        print(f"[ID: {result['id']}] | Diagnóstico: {result['diagnosis']}")
        print(f"Texto: {result['description'][:200]}...\n")