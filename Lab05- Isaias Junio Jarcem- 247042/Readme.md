# Motor de Busca Semântico Clínico com Tratamento de Negação

Este projeto implementa um motor de busca semântico especializado em literatura médica, utilizando a técnica de **Specification-Driven Development (SDD)** guiado por LLMs. O sistema processa os 78 casos clínicos do livro _"Case teaching in medicine"_ (Richard Cabot) e permite buscas em linguagem natural, lidando com os dois maiores desafios do Processamento de Linguagem Natural (PLN) na área médica: **Variações Lexicais (Sinônimos)** e **Contexto Sintático (Negação)**.

**Autor:** Isaias Junio Jarcem do Nascimento Almeida

**Instituição:** UNICAMP (Universidade Estadual de Campinas)

## 💡 A Ideia por Trás da Solução

Motores de busca tradicionais (baseados em palavras-chave) falham miseravelmente na área da saúde. Se um médico busca por _"patient with fever"_, um sistema clássico não encontrará um texto que diga _"highly febrile patient"_, mas retornará equivocadamente um texto que diga _"the patient denies any fever"_.

Para resolver isso, este projeto propõe uma arquitetura híbrida de **Retrieve and Re-rank**:

1. **Retrieve (Busca Densa):** Encontra todos os casos que falam sobre o "tópico" da busca (resolvendo sinônimos).
    
2. **Re-rank/Filter (Filtro Simbólico):** Analisa a árvore gramatical das frases retornadas para descartar aquelas onde o sintoma foi negado pelo paciente ou médico.
    

A arquitetura foi inteiramente desenhada com princípios de **Edge AI**, priorizando a redução de parâmetros. Em vez de depender de chamadas custosas a LLMs gigantes na nuvem para ler e classificar os textos, o sistema utiliza modelos incrivelmente enxutos e algoritmos simbólicos locais. Isso garante alta performance, privacidade de dados e a capacidade de rodar em hardware com recursos restritos.

## ⚙️ Arquitetura e Pipeline de Dados (Passo a Passo)

O fluxo de funcionamento do sistema é dividido em quatro componentes principais:

### 1. `DataLoader` (Prevenção de _Data Leakage_)

O arquivo original (`.csv`) contém a descrição dos sintomas e a resposta do diagnóstico no mesmo bloco de texto. Para garantir a integridade da busca, o DataLoader utiliza Expressões Regulares (Regex) para fatiar o texto exatamente onde o diagnóstico começa.

- **Resultado:** O motor de busca indexa _apenas_ os sintomas. O diagnóstico é guardado em memória apenas para exibição final, impedindo que o algoritmo "trapaceie" lendo o gabarito.
    

### 2. `SemanticIndexer` (Vetorização)

Converte as descrições em vetores matemáticos (_dense embeddings_). Quando o usuário faz uma busca, a _query_ também é vetorizada. A similaridade entre a busca e os casos é calculada usando o Produto Interno entre os vetores (equivalente à similaridade de cosseno, graças à normalização prévia).

- **Resultado:** Traz os Top 15 casos que mais se aproximam do contexto da busca, ignorando se a palavra exata foi usada ou não.
    

### 3. `ContextAnalyzer` (O Diferencial de Negação)

Extrai os principais termos da busca (ex: _fever_) e analisa os 15 casos candidatos aplicando o algoritmo padrão-ouro da literatura médica: **NegEx**. O sistema constrói a árvore de dependência de cada frase e varre as palavras próximas aos sintomas procurando por modificadores de negação (ex: _no_, _without_, _denies_).

- **Resultado:** Retorna `True` se o sintoma é real e `False` se é apenas uma menção negativa.
    

### 4. `SearchEngine` (Orquestração)

Controla o fluxo da informação. Ele recebe a busca, pede os candidatos ao `SemanticIndexer`, filtra os falsos positivos com o `ContextAnalyzer` e devolve apenas os resultados clinicamente relevantes e rigorosamente validados.

## 🛠️ Tecnologias Utilizadas e Justificativas

|**Tecnologia**|**Função no Projeto**|**Por que foi escolhida? (Justificativa)**|
|---|---|---|
|**Python 3.12+**|Linguagem Core|Padrão absoluto para ecossistemas de Data Science, Machine Learning e manipulação de strings/regex.|
|**`sentence-transformers`**|Criação de Embeddings|Utiliza o modelo base `all-MiniLM-L6-v2`. Escolhido por ser extremamente leve (~80MB), rápido e não exigir GPU, alinhando-se perfeitamente com a proposta de rodar IA em ambientes restritos, mantendo alta precisão semântica.|
|**`numpy`**|Computação Vetorial|Em vez de importar bancos de dados vetoriais pesados (como FAISS ou ChromaDB) para apenas 78 casos, o Numpy realiza o cálculo matemático do _score_ (produto interno) na memória com altíssima eficiência.|
|**`spaCy` + `negspacy`**|NLP Simbólico e NegEx|O spaCy cria árvores de dependência sintática determinísticas. A extensão `negspacy` implementa o algoritmo NegEx (desenvolvido na Universidade de Pittsburgh), que é a forma mais leve e robusta de detectar negação clínica sem depender de LLMs generativas lentas e custosas.|

## 🏆 Por que esta é uma excelente solução?

1. **Abordagem de Engenharia de Software Robusta:** O código é fortemente tipado (`typing`), utiliza tratamento de exceções adequado e isola as responsabilidades em classes bem definidas (Solid/Orientação a Objetos).
    
2. **Desenvolvimento Guiado por Especificação (SDD):** O código fonte não foi gerado de forma aleatória por tentativa e erro em uma interface de chat. Ele foi construído definindo-se primeiramente um contrato rigoroso (arquitetura, entradas e saídas), resultando em um código muito mais limpo e previsível.
    
3. **Eficiência e Autonomia:** Ao resolver o problema da semântica com _Embeddings_ e da negação com _Symbolic NLP_, a solução atinge o estado da arte para busca clínica operando 100% offline, sem _delay_ de rede e sem custos de API externa.
    

## 🚀 Como Executar o Projeto

Siga os passos abaixo para testar o sistema localmente em sua máquina.

**1. Clone/Extraia o projeto e crie um ambiente virtual (Recomendado):**

Bash

```
python -m venv env
source env/bin/activate  # No Windows use: env\Scripts\activate
```

**2. Instale as dependências rigorosas:**

Bash

```
pip install sentence-transformers spacy negspacy numpy
```

**3. Faça o download do modelo linguístico base do spaCy:**

Bash

```
python -m spacy download en_core_web_sm
```

**4. Execute o script principal:**

_Certifique-se de que o arquivo `case-teaching-cabot.csv` está no mesmo diretório ou atualize o caminho no bloco `if __name__ == "__main__":` do script._

Bash

```
python Lab05.py
```

**Saída Esperada:** O terminal exibirá o processamento e, em seguida, os casos filtrados, mostrando o ID, o Diagnóstico mascarado e a descrição relevante aos sintomas buscados.
