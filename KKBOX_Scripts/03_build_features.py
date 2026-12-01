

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
con.sql(f"""
    SELECT COUNT(*) - COUNT(COLUMNS(*))
    FROM members_clean
    """) # ~67% de missing dans bd (age) et ~65% dans le genre
4557382/6769473 # bd
4429505/6769473 # genre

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
# | Final dataset: one row per train client
# |-------------------------------------------------------------------------------------------

# Exploring the missing values left after joinning datasets with variables
# Il y a 109993 missing (~11% des clients) dans les variables associées aux membres (city, gender_missing et registered_via). Comme ces variables sont déjà catégoriques, ils sont considérés comme "missing" (une catégorie "missing" est ajoutée lorsque applicable).
# Il y a entre 2524 et 2533 missing (~0.25% des clients) dans les autres colonnes liées aux transactions.
con.sql(f"""
     SELECT COUNT(*) - COUNT(COLUMNS(*))
     FROM train_clean
     LEFT JOIN feat_members          USING (msno)
     LEFT JOIN feat_history          USING (msno)
     LEFT JOIN feat_past_churns      USING (msno)
     LEFT JOIN feat_last_transaction USING (msno)
         """)

# Qui sont les clients avec cumulative_days = NULL, pour aider à prendre la décision sur que faire avec ces missing. 
con.sql(f"""
    WITH tabl_a AS(
        SELECT t.msno
        FROM train_clean AS t
        LEFT JOIN feat_history          USING (msno)
        LEFT JOIN feat_past_churns      USING (msno)
        LEFT JOIN feat_last_transaction USING (msno)
        WHERE cumulative_days IS NULL OR median_plan_days IS NULL OR prop_auto_renew IS NULL OR n_cancels IS NULL OR n_free_plans IS NULL OR n_past_churns IS NULL OR recency_days IS NULL OR last_plan_days IS NULL OR last_auto_renew IS NULL OR last_is_cancel IS NULL OR last_free_plan IS NULL OR last_unpaid_plan IS NULL
    )
    SELECT *
    FROM tabl_a
    INNER JOIN transactions_clean USING (msno)
         """)

# rendu ici, mais attention :
### Il y a des informations tres pertinentes après les RENDU ICI, comme la combinaison des variables pour faire le jeu final. 
### Dans tout ça, je suis en train d'explorer pour comprendre qui sont les individus qui ont encore des NULL après avoir combiné les données, et ensuite pouvoir prendre de meilleures décision quant à la manière de gérer ces NULL
### Ceci est réglé pour les members, mais la requete ci-dessus (sans doute pas complète) sert à savoir à quoi correspondent les clients de transaction avec des NULL. Est-ce que ce sont de nouveaux clients ou quoi? 

# RENDU ICI ##################################################################################################################
# RENDU ICI ##################################################################################################################
# RENDU ICI ##################################################################################################################
# RENDU ICI ##################################################################################################################
# RENDU ICI ##################################################################################################################
# RENDU ICI ##################################################################################################################
# RENDU ICI ##################################################################################################################
# RENDU ICI ##################################################################################################################
# RENDU ICI ##################################################################################################################
# RENDU ICI ##################################################################################################################




# Construction du jeu de données
con.sql(f"""
    SELECT
        t.msno,
        t.is_churn,

        -- members (clients absent from members but present in the train set are treated as missing)
        COALESCE(m.city, 'missing')           AS city,
        COALESCE(m.gender_missing, 1)         AS gender_missing,
        COALESCE(m.registered_via, 'missing') AS registered_via,



    FROM train_clean                AS t
    LEFT JOIN feat_members          AS m USING (msno)
    LEFT JOIN feat_history          USING (msno)
    LEFT JOIN feat_past_churns      USING (msno)
    LEFT JOIN feat_last_transaction USING (msno)
    """)



        -- history (no transaction = nothing counted)
        COALESCE(h.cumulative_days, 0)        AS cumulative_days,
        h.median_plan_days,
        h.prop_auto_renew,
        COALESCE(h.n_cancels, 0)              AS n_cancels,
        COALESCE(h.n_free_plans, 0)           AS n_free_plans,
        COALESCE(p.n_past_churns, 0)          AS n_past_churns,

        -- last transaction (left NULL when there is no transaction before the cutoff)
        l.recency_days,
        l.last_plan_days,
        l.last_auto_renew,
        l.last_is_cancel,
        l.last_free_plan,
        l.last_unpaid_plan


# cumulative_days
# median_plan_days
# prop_auto_renew
# n_cancels
# n_free_plans
# n_past_churns
# recency_days
# last_plan_days
# last_auto_renew
# last_is_cancel
# last_free_plan
# last_unpaid_plan

# TODO
### Faire en sorte qu'il n'y a plus de NULL (COALESCE)
### Vérifier qu'il n'y a plus de NULL
### Vérifier qu'il n'y a qu'une ligne par client (pas de dupliqués)
### Exporter le résultat? Ou le gérer ici?


con.sql("SELECT * FROM transactions_clean LIMIT 5").df()
test 

# voir la correlation entre churn et les autres variables, juste pour explorer. 

############

# À vérifier avant la régression logistique :
#   - corrélation entre median_plan_days et last_plan_days. Si elle est très forte, garder median_plan_days
#     et remplacer last_plan_days par un indicateur « dernier plan différent du plan habituel ».


con.sql("SELECT * FROM train_clean LIMIT 6")
con.sql("SELECT * FROM members_clean LIMIT 6").df()
con.sql("SELECT * FROM transactions_clean LIMIT 6").df()
con.sql("SELECT * FROM user_logs_clean LIMIT 6")


##################################################################

# il manque:
### Variables de comportement d'écoute des clients:

# train_clean, members_clean, transactions_clean, user_logs_clean



test

# model(is_churn ~ city + bd + gender + registered_via + )

# city = ville
# bd = age au moment de la premiere registration (j'imagine)
# gender = genre
# registered_via = méthode de registration


# choses a tester
### VIF
### colinearite
### distribution
### ...

######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################


# A FAIRE
### Commencer à mettre sur github
### IL FAUDRAIT FAIRE UNE BREVE DESCRIPTION AU DEBUT DES SCRIPTS
### ENSUITE IL RESTERA A CREER LES VARIABLES
### A NOTER QU'IL FAUDRA UTILISER LES MEMES FILTES ET LES MEMES VARIABLES DANS LE TRAIN ET LE TEST SET



######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################

con.sql("SELECT * FROM train_clean LIMIT 6")
con.sql("SELECT * FROM members_clean LIMIT 6").df()
con.sql("SELECT * FROM transactions_clean LIMIT 6").df()
con.sql("SELECT * FROM user_logs_clean LIMIT 6")










######################################################################################################################################
######################################################################################################################################
######################################################################################################################################
######################################################################################################################################



Écoute (user_logs_clean)
    Pour chaque fenêtre de 7, 30 et 90 jours avant la date de coupure :
        nombre de jours actifs ;
        nombre total de secondes écoutées ;
        nombre de chansons uniques ;
        proportion de chansons sautées (num_25 / total des écoutes) ;
        proportion de chansons écoutées jusqu'au bout (num_100 / total des écoutes) ;
        diversité (num_unq / total des écoutes) ;
        variabilité de l'écoute (régulière ou en dents de scie), par exemple l'écart-type des secondes par jour.

    Sans fenêtre :
        nombre de jours depuis la dernière écoute ;
        tendance : écoute des 2 dernières semaines divisée par celle des 2 semaines précédentes.

Transactions (transactions_clean)
    a déjà eu des plans de durées différentes (oui / non) ;
    nombre total de transactions ;
    changement de méthode de paiement (oui / non, ou nombre de méthodes différentes).

À considérer, d'après l'exploration
    Ces variables ne sont pas dans tes notes, mais elles découlent de tes décisions de nettoyage :
    distinguer les plans gratuits (prix catalogue de 0) des plans payants non payés (prix catalogue positif, montant payé de 0, donc promotion ou paiement échoué) ;
    jours restants avant l'expiration, à la date de coupure (plafonnés, par exemple à 365, à cause des expirations lointaines) ;
    la dernière transaction est-elle une annulation (oui / non).