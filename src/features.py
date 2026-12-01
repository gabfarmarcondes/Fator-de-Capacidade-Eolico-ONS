"""Transforma a base diária em uma tabela de aprendizado supervisionado.

Cada linha representa uma previsão feita no fim do dia D para o dia D+1 (a
coluna `data` é o dia previsto, D+1). Regra de ouro: todo atributo usa só o que
já era conhecido no fim do dia D.

- FC e vento observados: só até o dia D (defasagens e médias que terminam em D).
- Calendário e feriados de D+1: conhecidos com antecedência.
- Previsão de vento para D+1: emitida 48 h antes de cada hora (já existia em D).
- Vento observado em D+1: NÃO é conhecido em D. Fica só no conjunto "oráculo",
  usado como referência do melhor caso, nunca como modelo válido.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INICIO_SERIE = pd.Timestamp("2022-01-01")

GRUPOS = {
    "historico": ["fc_ontem", "fc_2d", "fc_3d", "fc_7d", "fc_media_7d", "fc_media_30d", "fc_desvio_7d"],
    "calendario": ["dia_ano_sen", "dia_ano_cos", "dia_semana", "domingo", "sabado", "tendencia_anos"],
    "feriados": ["feriado_nacional", "carnaval", "dia_nao_util"],
    "clima_observado": ["vento_ontem", "vento_media_3d", "vento_cubo_ontem"],
    "clima_previsto": ["vento_previsto", "vento_previsto_cubo", "vento_previsto_menos_ontem"],
    "oraculo": ["vento_real_do_dia", "vento_real_do_dia_cubo"],
}

# Experimentos de integração (mesmas divisões temporais para todos)
CONJUNTOS = {
    "A. histórico + calendário": GRUPOS["historico"] + GRUPOS["calendario"],
    "B. A + feriados": GRUPOS["historico"] + GRUPOS["calendario"] + GRUPOS["feriados"],
    "C. A + clima": GRUPOS["historico"] + GRUPOS["calendario"] + GRUPOS["clima_observado"],
    "D. A + feriados + clima": (GRUPOS["historico"] + GRUPOS["calendario"] + GRUPOS["feriados"]
                                + GRUPOS["clima_observado"]),
}
# Experimento com a previsão de vento (só existe desde mar/2024)
CONJUNTOS_PREVISAO = {
    "D. A + feriados + clima": CONJUNTOS["D. A + feriados + clima"],
    "E. D + previsão de vento": CONJUNTOS["D. A + feriados + clima"] + GRUPOS["clima_previsto"],
    # Com menos de 2 anos de treino, a tendência linear extrapola mal: testamos sem ela
    "F. E sem tendência": [c for c in CONJUNTOS["D. A + feriados + clima"] + GRUPOS["clima_previsto"]
                           if c != "tendencia_anos"],
    "Oráculo: D + vento real de D+1": CONJUNTOS["D. A + feriados + clima"] + GRUPOS["oraculo"],
}


def montar_tabela(base: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por dia previsto (D+1), com o alvo `fc` e todos os atributos."""
    b = base.sort_values("data").set_index("data")
    fc, vento = b["fc"], b["vento_100m_ms"]
    t = pd.DataFrame(index=b.index)
    t["fc"] = fc                                              # alvo: FC do dia previsto

    # Histórico: shift(1) = valor do dia D, o último conhecido
    t["fc_ontem"] = fc.shift(1)
    t["fc_2d"] = fc.shift(2)
    t["fc_3d"] = fc.shift(3)
    t["fc_7d"] = fc.shift(7)
    t["fc_media_7d"] = fc.shift(1).rolling(7).mean()
    t["fc_media_30d"] = fc.shift(1).rolling(30).mean()
    t["fc_desvio_7d"] = fc.shift(1).rolling(7).std()

    # Calendário do dia previsto
    dia_ano = b.index.dayofyear
    t["dia_ano_sen"] = np.sin(2 * np.pi * dia_ano / 365.25)
    t["dia_ano_cos"] = np.cos(2 * np.pi * dia_ano / 365.25)
    t["dia_semana"] = b["dia_semana"]
    t["domingo"] = (b["dia_semana"] == 6).astype(int)
    t["sabado"] = (b["dia_semana"] == 5).astype(int)
    t["tendencia_anos"] = (b.index - INICIO_SERIE).days / 365.25

    # Feriados do dia previsto
    for col in ["feriado_nacional", "carnaval", "dia_nao_util"]:
        t[col] = b[col].astype(int)

    # Clima observado: só até o dia D
    t["vento_ontem"] = vento.shift(1)
    t["vento_media_3d"] = vento.shift(1).rolling(3).mean()
    t["vento_cubo_ontem"] = b["vento_100m_cubo"].shift(1)

    # Previsão de vento para D+1 (emitida antes do fim do dia D)
    t["vento_previsto"] = b["vento_previsto_100m_ms"]
    t["vento_previsto_cubo"] = b["vento_previsto_100m_cubo"]
    t["vento_previsto_menos_ontem"] = b["vento_previsto_100m_ms"] - vento.shift(1)

    # Oráculo (vazamento proposital, só como referência)
    t["vento_real_do_dia"] = vento
    t["vento_real_do_dia_cubo"] = b["vento_100m_cubo"]

    # Baselines
    t["baseline_ontem"] = fc.shift(1)
    t["baseline_semana_anterior"] = fc.shift(7)

    # Colunas de apoio para a análise de erros
    t["mes"] = b["mes"]
    t["nome_feriado"] = b["nome_feriado"]
    t["vento_real_apoio"] = vento
    return t.iloc[30:]          # os primeiros 30 dias não têm histórico completo
