**Contexto e Papel:** Atue como um Engenheiro de Machine Learning Sênior especialista em Processamento de Linguagem Natural (NLP) e aplicações em Data Science. Sua tarefa é codificar um motor de busca semântica em Python para casos clínicos, utilizando a abordagem de _Specification-Driven Development_ (SDD).

**O Problema:** Temos o livro "Case teaching in medicine" de Richard Cabot, contendo 78 casos clínicos de treinamento. Precisamos de um sistema que receba uma consulta em linguagem natural (ex: "patient with fever") e retorne os casos mais aderentes. Desafios a serem resolvidos:

1. **Sinônimos e Variações Lexicais:** A consulta "fever" deve ser capaz de encontrar textos que usam a palavra "febrile" ou "high temperature".
    
2. **Contexto e Negação:** O sistema não deve retornar textos onde a condição está negada (ex: "patient denies fever", "no fever").
    

**Especificação da Arquitetura do Código:** Você deve implementar um pipeline _Retrieve and Re-rank_ contendo exatamente as 4 classes abaixo. Todo o código deve ser tipado e comentado.

**1. Classe `DataLoader`**

- **Responsabilidade:** Carregar o texto base.
    
- **Método:** `load_cases(file_path: str) -> List[Dict]`
    
- **Comportamento:** Deve ler os dados (assuma que recebe um CSV com as colunas `id`, `description`, `diagnosis`) e retornar uma lista de dicionários. A busca só será feita na coluna `description` para evitar _data leakage_ com o diagnóstico.
    

**2. Classe `SemanticIndexer`**

- **Responsabilidade:** Tratar o problema de variações lexicais usando _Dense Embeddings_.
    
- **Tecnologia Exigida:** `sentence-transformers` (ex: `all-MiniLM-L6-v2`) e uma estrutura de busca vetorial (pode ser Numpy puro usando similaridade de cosseno ou FAISS).
    
- **Métodos:** * `build_index(cases: List[Dict]) -> None`: Processa as descrições e constrói o índice na memória.
    
    - `retrieve_candidates(query: str, top_n: int = 15) -> List[Dict]`: Transforma a `query` em vetor e retorna os `top_n` casos mais similares matematicamente.
        

**3. Classe `ContextAnalyzer`**

- **Responsabilidade:** Tratar o problema de negação sintática nos candidatos retornados pelo indexador.
    
- **Tecnologia Exigida:** `spaCy` e a biblioteca `negspacy` (implementação do algoritmo NegEx).
    
- **Método:** `validate_negation(query_terms: List[str], text: str) -> bool`
    
- **Comportamento:** O método deve analisar a árvore de dependências do texto do caso clínico. Se os termos buscados estiverem classificados como negados pelo `negspacy` (ex: entidade detectada, mas com flag de negação ativa), o método deve retornar `False`. Caso contrário, retorna `True`.
    

**4. Classe `SearchEngine`**

- **Responsabilidade:** Orquestrar o fluxo.
    
- **Métodos:**
    
    - `__init__(indexer: SemanticIndexer, analyzer: ContextAnalyzer)`
        
    - `search(query: str, top_k: int = 5) -> List[Dict]`
        
- **Comportamento do `search`:**
    
    1. Passa a consulta pelo `SemanticIndexer` pedindo os 15 melhores candidatos.
        
    2. Extrai os termos principais da consulta (substantivos/sintomas).
        
    3. Passa os candidatos pelo `ContextAnalyzer` para filtrar e remover os que contêm os termos negados.
        
    4. Retorna os `top_k` remanescentes de maior pontuação vetorial.
        

**Saída Esperada:** Forneça o código Python completo contendo essas classes e um bloco `if __name__ == "__main__":` simulando a execução do sistema com dados _mockados_ e a query "patient with fever", mostrando como ele ignoraria um texto falso positivo como "the patient presented no fever".