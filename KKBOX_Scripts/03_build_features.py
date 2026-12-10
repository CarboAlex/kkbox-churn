

# TODO
### Variables de comportement d'écoute des clients (user_logs)


# Builds the modeling variables (one row per client) from the cleaned views, using only data up to the
# cutoff date, and exports them to KKBOX_Data/features_train.parquet.


# |-------------------------------------------------------------------------------------------
# | Data directory
# |-------------------------------------------------------------------------------------------
import os
if os.path.isdir("KKBOX_Scripts"):   # console started in the project folder: move into the scripts folder
    os.chdir("KKBOX_Scripts")

from config import DATA_DIR as data_dir
from config import CUTOFF_DATE_TRAIN


# |-------------------------------------------------------------------------------------------
# | Libraries
# |-------------------------------------------------------------------------------------------
import duckdb
import pandas as pd
from scipy.stats import chi2_contingency
from scipy.stats.contingency import association
from clean_views import create_clean_views


# |-------------------------------------------------------------------------------------------
# | Connection and cleaned views
# |-------------------------------------------------------------------------------------------
con = duckdb.connect()
create_clean_views(con)


# |-------------------------------------------------------------------------------------------
# | Members variables
# |-------------------------------------------------------------------------------------------

# ---------- Missing values ----------
con.sql("""
    SELECT
        ROUND(AVG((bd IS NULL)::INTEGER), 3)     AS prop_bd_missing,
        ROUND(AVG((gender IS NULL)::INTEGER), 3) AS prop_gender_missing
    FROM members_clean
    """)   # bd: ~67%, gender: ~65% (all members, not only train clients)


# ---------- gender ----------
# Observation: gender is missing for ~65% of clients. Churn rates are almost identical for female and
#              male clients (12.99% vs 12.90%), but clients with unknown gender churn about half as often
#              (6.36% vs 12.94% for clients with known gender).
#              - female vs male: p = 0.44, Cramér's V = 0.001. With ~390,000 clients, even a small difference
#                would be detected, so this is strong evidence of no meaningful difference.
#              - known vs unknown: p < 0.001, Cramér's V = 0.11, relative risk ≈ 0.5. With ~1M clients the
#                p-value is not informative; the difference is judged on its size.
# Decision:    the female/male distinction is dropped; only an indicator of missing gender is kept.
# Rationale:   the information that predicts churn is whether the gender is known, not the gender itself.
#              The cause of missing values is unknown (client choice or data collection), so this indicator
#              is used for prediction only, not for causal interpretation.

# Number of clients and churn rate by gender (missing gender grouped as 'unknown')
gender_count = con.sql(f"""
    SELECT
        COALESCE(b.gender, 'unknown')                 AS gender,
        SUM(a.is_churn)                               AS n_churn,
        COUNT(*)                                      AS n_users,
        COUNT(*) - SUM(a.is_churn)                    AS n_no_churn,
        ROUND(SUM(a.is_churn) / COUNT(a.is_churn), 4) AS rate_churn
    FROM train_clean AS a
    LEFT JOIN members_clean AS b
        USING (msno)
    GROUP BY gender
                        """).df()

# Chi-square test and effect size: female vs male
gender_count_fm = gender_count.loc[
    gender_count["gender"].isin(["female", "male"]),
    ["n_churn", "n_no_churn"]
]
chi2_contingency(gender_count_fm)                           # p = 0.44
association(gender_count_fm.astype(int), method="cramer")   # Cramér's V = 0.001

# Chi-square test and effect size: known vs unknown gender
# (female and male are grouped as 'known', since their churn rates do not differ)
gender_known = gender_count.loc[
    gender_count["gender"].isin(["female", "male"]),
    ["n_churn", "n_users", "n_no_churn"]
].sum().to_frame().T
gender_known["gender"] = "known"
gender_known["rate_churn"] = round(gender_known["n_churn"] / gender_known["n_users"], 4)
gender_count = pd.concat([gender_count, gender_known], ignore_index=True)

gender_count_uk = gender_count.loc[
    gender_count["gender"].isin(["unknown", "known"]),
    ["n_churn", "n_no_churn"]
]
chi2_contingency(gender_count_uk)                           # p < 0.001
association(gender_count_uk.astype(int), method="cramer")   # Cramér's V = 0.11

# ---------- bd ----------
# Observation: churned clients are slightly younger (median 26 vs 28 years), and age is missing for ~65% of
#              clients, more often for retained clients (62%) than for churned clients (41%).
# Decision:    bd is excluded from the model.
# Rationale:   small effect, and the information carried by missing age is already captured by
#              gender_missing (97% of clients have either both or neither missing).

# ---------- View: feat_members (city, gender_missing, registered_via) ----------
con.sql("""
    CREATE OR REPLACE VIEW feat_members AS
    SELECT
        msno,
        CAST(city AS VARCHAR)           AS city,
        (gender IS NULL)::INTEGER       AS gender_missing,
        CAST(registered_via AS VARCHAR) AS registered_via
    FROM members_clean
    """)


# |-------------------------------------------------------------------------------------------
# | Transactions variables
# |-------------------------------------------------------------------------------------------
# Règles communes :
#   - une ligne par client de train_clean ;
#   - calculées à partir de transactions_clean, uniquement avec transaction_date <= date de coupure
#     (2017-02-28 pour train_v2, voir CUTOFF_DATE_TRAIN dans config.py) ;
#   - « dernière transaction » = transaction la plus récente avant ou à la date de coupure.
#
# ---------- Fidélité et historique ----------
#
# cumulative_days : temps d'abonnement cumulé (en jours)
#   Définition : somme de payment_plan_days des transactions qui ne sont pas des annulations.
#   Justification : mesure la durée réelle d'abonnement, en tenant compte des clients qui se sont
#   désabonnés puis réabonnés. La durée entre la première et la dernière transaction ne les distinguerait
#   pas des clients restés abonnés sans interruption.
#   Limites : l'historique commence le 2015-01-01 (valeur tronquée pour les clients plus anciens) ;
#   les transactions de 2015 dont payment_plan_days est NULL ne sont pas comptées.
#
# n_past_churns : nombre de désabonnements passés
#   Définition : nombre de transactions d'abonnement (hors annulations) faites 30 jours ou plus après
#   l'expiration de l'abonnement précédent, c'est-à-dire le nombre de retours après un départ.
#   Même seuil que la cible is_churn (pas de nouvel abonnement dans les 30 jours suivant l'expiration).
#   Justification : un client déjà parti une fois a vraisemblablement plus de risques de repartir.
#   Limites : un départ sans retour avant la date de coupure n'est pas compté (aucune transaction
#   ne le « révèle ») ; approximation de la définition de KKBOX, qui tient aussi compte des
#   annulations qui ramènent la date d'expiration plus tôt.
#
# recency_days : récence (en jours)
#   Définition : nombre de jours entre la dernière transaction et la date de coupure.
#   Justification : distingue un client actif récemment d'un client inactif depuis longtemps,
#   à temps d'abonnement cumulé égal.
#   À noter : son interprétation dépend de la durée du dernier plan (un plan annuel payé il y a
#   11 mois donne une grande récence sans désengagement) ; interaction à tester plus tard.
#
# ---------- Durée des plans ----------
#
# median_plan_days : durée médiane des plans (en jours)
#   Définition : médiane de payment_plan_days sur l'ensemble des transactions du client.
#   Justification : comportement habituel. La médiane plutôt que la moyenne évite qu'un plan
#   exceptionnel (ex. : un plan annuel parmi 30 plans mensuels) biaise la valeur.
#
# last_plan_days : durée du dernier plan (en jours, ou en catégories pour la régression logistique)
#   Définition : payment_plan_days de la dernière transaction.
#   Justification : situation actuelle ; c'est le plan qui arrive à expiration et dont on prédit
#   le renouvellement.
#   À noter : très corrélée à median_plan_days (la majorité des clients prennent toujours des plans
#   de 30 jours). Alternative si la corrélation est trop forte : un indicateur
#   « dernier plan différent du plan habituel ».
#
# ---------- Renouvellement automatique ----------
#
# last_auto_renew : renouvellement automatique de la dernière transaction (0/1)
#   Justification : situation actuelle ; un client sans renouvellement automatique doit poser
#   un geste actif pour rester abonné.
#
# prop_auto_renew : proportion des transactions avec renouvellement automatique (0 à 1)
#   Justification : comportement habituel. Calculée comme la moyenne de is_auto_renew
#   (la moyenne d'une variable 0/1 est la proportion de 1).
#
# ---------- Annulations ----------
#
# last_is_cancel : la dernière transaction est une annulation (0/1)
#   Justification : situation actuelle ; une annulation récente est un signal direct de départ possible.
#
# n_cancels : nombre d'annulations passées
#   Définition : somme de is_cancel (et non COUNT, qui compterait toutes les transactions).
#   Justification : historique d'annulations. À interpréter avec la taille de l'historique
#   (cumulative_days), puisqu'une annulation n'a pas le même poids sur 1 mois que sur 2 ans.
#
# ---------- Paiement ----------
#
# Hypothèse commune aux variables de plans gratuits (last_free_plan, n_free_plans) :
#   une transaction avec plan_list_price = 0 et actual_amount_paid = 0 est interprétée comme un plan
#   gratuit (essai ou promotion). La page Kaggle ne le confirme pas ; l'hypothèse repose sur l'exploration
#   (surtout des plans de 7 jours, présents de 2015 à 2017, prix catalogue et montant payé toujours
#   cohérents). Les transactions de 2015 dont plan_list_price est NULL sont considérées comme non gratuites
#   (la plupart ont un montant payé positif). Les annulations sont exclues : une annulation d'un plan
#   gratuit a aussi plan_list_price = 0 et actual_amount_paid = 0, sans être un nouveau plan gratuit.
#
# last_free_plan : la dernière transaction est un plan gratuit (0/1)
#   Définition : plan_list_price = 0 et actual_amount_paid = 0 pour la dernière transaction, hors annulations.
#   Justification : situation actuelle ; un client en essai gratuit n'a pas encore payé pour le plan
#   qui arrive à expiration, et n'est donc pas encore engagé. Son risque de départ est
#   vraisemblablement plus élevé.
#
# n_free_plans : nombre de plans gratuits dans l'historique du client
#   Définition : nombre de transactions avec plan_list_price = 0 et actual_amount_paid = 0, hors annulations.
#   Justification : comportement habituel ; un client qui enchaîne les offres gratuites est
#   vraisemblablement moins attaché au service.
#   À noter : distribution à vérifier ; si la plupart des clients ont 0 ou 1, utiliser une version
#   plafonnée ou un indicateur 0/1 (« a déjà eu un plan gratuit »).
#
# last_unpaid_plan : la dernière transaction est un plan payant non payé (0/1)
#   Définition : plan_list_price > 0 et actual_amount_paid = 0 pour la dernière transaction, hors
#   annulations (une annulation garde le prix catalogue du plan avec un montant payé de 0 ; sans cette
#   exclusion, la variable capterait surtout des annulations, voir le croisement avec is_cancel).
#   Justification : correspond à une promotion à 100 % (ex. : premier mois offert) ou à un paiement
#   automatique échoué (voir l'exploration de actual_amount_paid). Un paiement échoué est un signal
#   de départ potentiellement fort, et une promotion peut attirer des clients moins fidèles.
#   À noter : ces deux situations ne peuvent pas être distinguées avec les données disponibles.
#
# ---------- Variables envisagées mais non créées ----------
#
#   - nombre total de transactions : très corrélé à cumulative_days ;
#   - proportion d'annulations : se déduit de n_cancels et de la taille de l'historique ;
#   - last_discount (prix catalogue - montant payé) : redondante avec last_free_plan et last_unpaid_plan,
#     et faussée par les annulations (montant payé de 0 sans réel rabais).

# ---------- View: feat_history (cumulative_days, median_plan_days, prop_auto_renew, n_cancels, n_free_plans) ----------
con.sql(f"""
    CREATE OR REPLACE VIEW feat_history AS
    SELECT
        msno,
        SUM(payment_plan_days) FILTER (WHERE is_cancel = 0) AS cumulative_days,
        MEDIAN(payment_plan_days)                           AS median_plan_days,
        AVG(is_auto_renew)                                  AS prop_auto_renew,
        SUM(is_cancel)                                      AS n_cancels,
        COUNT(*) FILTER (WHERE plan_list_price = 0 AND actual_amount_paid = 0 AND is_cancel = 0) AS n_free_plans
    FROM transactions_clean
    WHERE transaction_date <= DATE '{CUTOFF_DATE_TRAIN}'
    GROUP BY msno
    """)

# ---------- View: feat_past_churns (n_past_churns) ----------
con.sql(f"""
    CREATE OR REPLACE VIEW feat_past_churns AS
    WITH tx AS (
        -- Step 1: for each subscription transaction, the expiration date of the previous one (same client)
        SELECT
            msno,
            transaction_date,
            LAG(membership_expire_date) OVER (
                PARTITION BY msno
                ORDER BY transaction_date, membership_expire_date
            ) AS prev_expire_date
        FROM transactions_clean
        WHERE is_cancel = 0
          AND transaction_date <= DATE '{CUTOFF_DATE_TRAIN}'
    )
    -- Step 2: count, for each client, the transactions made 30 days or more after the previous expiration
    SELECT
        msno,
        COUNT(*) FILTER (WHERE date_diff('day', prev_expire_date, transaction_date) >= 30) AS n_past_churns
    FROM tx
    GROUP BY msno
    """)

# ---------- View: feat_last_transaction (recency_days, last_plan_days, last_auto_renew, last_is_cancel, last_free_plan, last_unpaid_plan) ----------
con.sql(f"""
    CREATE OR REPLACE VIEW feat_last_transaction AS
    WITH table_a AS (
        SELECT
            *,
            ROW_NUMBER() OVER (
                PARTITION BY msno
                ORDER BY transaction_date DESC, is_cancel DESC, membership_expire_date DESC
            ) AS rank_recent
        FROM transactions_clean
        WHERE transaction_date <= DATE '{CUTOFF_DATE_TRAIN}'
    )
    SELECT
        msno,
        date_diff('day', transaction_date, DATE '{CUTOFF_DATE_TRAIN}') AS recency_days,
        payment_plan_days                                              AS last_plan_days,
        is_auto_renew                                                  AS last_auto_renew,
        is_cancel                                                      AS last_is_cancel,
        CASE WHEN plan_list_price = 0 AND actual_amount_paid = 0 AND is_cancel = 0 THEN 1 ELSE 0 END AS last_free_plan,
        CASE WHEN plan_list_price > 0 AND actual_amount_paid = 0 AND is_cancel = 0 THEN 1 ELSE 0 END AS last_unpaid_plan
    FROM table_a
    WHERE rank_recent = 1
    """)


# |-------------------------------------------------------------------------------------------
# | Final dataset: one row per client with at least one transaction before the cutoff
# |-------------------------------------------------------------------------------------------

# ---------- Clients without any transaction before the cutoff ----------
# Observation: 2524 clients (0.26%) have no transaction on or before the cutoff date: all their
#              transactions are in March 2017 (new clients). They account for all the NULL values in
#              the last-transaction variables (recency_days, last_plan_days, etc.) after the join.
#              Their churn rate is 54.7%, vs 8.9% for clients with at least one transaction before
#              the cutoff.
# Decision:    these clients are removed; the model covers clients with at least one transaction
#              on or before the cutoff date.
# Rationale:   no transaction variable can be observed for them at the cutoff date, and using their March
#              transactions would leak information from after the cutoff. The only information available
#              is the absence of history, which is captured by the churn rate of this group (54.7%): for
#              prediction, such clients would be given this rate.

# Churn rate of clients with and without transactions before the cutoff
con.sql("""
    SELECT
        t.msno IN (SELECT msno FROM feat_last_transaction) AS has_tx_before_cutoff,
        COUNT(*)                                           AS n_clients,
        ROUND(AVG(t.is_churn), 4)                          AS churn_rate
    FROM train_clean AS t
    GROUP BY has_tx_before_cutoff
        """)

# ---------- Remaining NULL values in transaction variables ----------
# Observation: after removing new clients, 9 clients still have cumulative_days = NULL, all examined
#              individually: 4 have only cancellations before the cutoff, 5 have only 2015 transactions
#              with payment_plan_days not recorded (NULL). For the same reason, median_plan_days is NULL
#              for 2 clients and last_plan_days for 6.
# Decision:    cumulative_days = 0 and n_past_churns = 0 for clients with only cancellations; other NULL
#              values are kept and imputed with the median at modeling (median computed on the training
#              data only).
# Rationale:   with only cancellations, no subscription day was kept and no return after a churn
#              occurred, so 0 is the true value. For the others, the plan length is unknown, not zero;
#              these clients represent less than 0.001% of the data.

# Create and export final dataset
con.sql(f"""
    COPY (
        SELECT
            t.msno,
            t.is_churn,

            -- members (clients absent from members are treated as missing)
            COALESCE(m.city, 'missing')           AS city,
            COALESCE(m.gender_missing, 1)         AS gender_missing,
            COALESCE(m.registered_via, 'missing') AS registered_via,

            -- history
            CASE WHEN p.msno IS NULL THEN 0 ELSE h.cumulative_days END AS cumulative_days,  -- only cancellations: 0 days kept
            h.median_plan_days,                                                             -- NULL for 2 clients: imputed at modeling
            h.prop_auto_renew,
            h.n_cancels,
            h.n_free_plans,
            COALESCE(p.n_past_churns, 0)          AS n_past_churns,                          -- only cancellations: no return after a churn

            -- last transaction
            l.recency_days,
            l.last_plan_days,                                                               -- NULL for 6 clients: imputed at modeling
            l.last_auto_renew,
            l.last_is_cancel,
            l.last_free_plan,
            l.last_unpaid_plan

        FROM train_clean                     AS t
        LEFT JOIN feat_members               AS m ON t.msno = m.msno
        LEFT JOIN feat_history               AS h ON t.msno = h.msno
        LEFT JOIN feat_past_churns           AS p ON t.msno = p.msno
        LEFT JOIN feat_last_transaction      AS l ON t.msno = l.msno
        WHERE t.msno IN (SELECT msno FROM feat_last_transaction)   -- new clients removed (see above)
    ) TO '{data_dir / "features_train.parquet"}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """)

# Checks: number of rows, one row per client, remaining NULL per column
df = pd.read_parquet(data_dir / "features_train.parquet")
len(df)                        # 968,436 clients
df["msno"].duplicated().sum()  # 0
df.isna().sum()                # cumulative_days: 5, median_plan_days: 2, last_plan_days: 6