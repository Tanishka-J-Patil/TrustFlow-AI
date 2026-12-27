"""Unit and integration test suite for TrustFlow AI (UNSW-NB15 only)."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from pymongo import MongoClient

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import main
from trustflow.preprocessing import transform_unsw_df
from trustflow.rag import RAGEngine, check_explanation_grounding, generate_grounded_explanation
from trustflow.routing import apply_calibrator_probs, route_probability, select_thresholds_or_human_review
from trustflow.schemas import UNSW_REDUCED_COLS, validate_csv_dataframe


def _sample_unsw_event(**overrides):
    base = {
        "sttl": 31.0,
        "ct_state_ttl": 0.0,
        "tcprtt": 0.0007,
        "dttl": 29.0,
        "ct_srv_dst": 4.0,
        "ackdat": 0.0002,
        "dload": 50000.0,
        "ct_dst_src_ltm": 2.0,
        "synack": 0.0005,
        "dinpkt": 0.5,
        "sbytes": 1500.0,
        "rate": 1000.0,
    }
    base.update(overrides)
    return base


class UnitCoreTests(unittest.TestCase):
    def test_routing_all_three_decisions(self):
        self.assertEqual(route_probability(0.10, 0.20, 0.75), ("AUTO_CLEAR", "Normal"))
        self.assertEqual(route_probability(0.20, 0.20, 0.75), ("HUMAN_REVIEW", "Uncertain"))
        self.assertEqual(route_probability(0.50, 0.20, 0.75), ("HUMAN_REVIEW", "Uncertain"))
        self.assertEqual(route_probability(0.75, 0.20, 0.75), ("HUMAN_REVIEW", "Uncertain"))
        self.assertEqual(route_probability(0.90, 0.20, 0.75), ("AUTO_ESCALATE", "Attack"))

    def test_threshold_fallback_sends_all_to_human_review(self):
        sweep = [
            {"low_threshold": 0.1, "high_threshold": 0.9, "automation_rate": 0.4, "automated_error_rate": 0.12},
            {"low_threshold": 0.2, "high_threshold": 0.8, "automation_rate": 0.7, "automated_error_rate": 0.20},
        ]
        low_t, high_t, chosen, met = select_thresholds_or_human_review(sweep, max_error_rate=0.02)
        self.assertFalse(met)
        self.assertEqual((low_t, high_t), (0.0, 1.0))
        self.assertEqual(chosen["human_review_rate"], 1.0)
        for prob in (0.0, 0.01, 0.5, 0.99, 1.0):
            self.assertEqual(route_probability(prob, low_t, high_t), ("HUMAN_REVIEW", "Uncertain"))

    def test_csv_validation_missing_columns_raises(self):
        df = pd.DataFrame([{"sttl": 31.0}])
        with self.assertRaises(ValueError):
            validate_csv_dataframe(df, dataset="unsw_nb15")

    def test_csv_validation_unsw_valid_and_invalid(self):
        df = pd.DataFrame([
            _sample_unsw_event(),
            _sample_unsw_event(sttl=999.0),  # > 255 invalid
        ])
        valid_idx, valid_recs, row_errs = validate_csv_dataframe(df, dataset="unsw_nb15")
        self.assertEqual(valid_idx, [1])
        self.assertEqual(len(valid_recs), 1)
        self.assertEqual(row_errs[0]["row_index"], 2)

    def test_unsw_preprocessing_and_calibration(self):
        df = pd.DataFrame([_sample_unsw_event()])
        proc = transform_unsw_df(df[UNSW_REDUCED_COLS], main.unsw_artifacts["prep_params"], scale=False)
        self.assertEqual(len(proc), 1)
        self.assertIn("sttl", proc.columns)

        cal_path = os.path.join(ROOT_DIR, "artifacts", "unsw_nb15", "calibrator.joblib")
        bundle = joblib.load(cal_path)
        cal_probs = apply_calibrator_probs(
            np.array([0.05, 0.50, 0.95]),
            bundle["calibrator"],
            method=bundle["method"],
        )
        self.assertEqual(len(cal_probs), 3)
        self.assertTrue(np.all((cal_probs >= 0.0) & (cal_probs <= 1.0)))

    def test_unsw_splits_have_zero_12_feature_overlap(self):
        split_dir = os.path.join(ROOT_DIR, "data", "unsw_nb15", "splits")
        tr = pd.read_csv(os.path.join(split_dir, "train.csv"))
        va = pd.read_csv(os.path.join(split_dir, "val.csv"))
        te = pd.read_csv(os.path.join(split_dir, "test.csv"))

        tr_keys = set(map(tuple, tr[UNSW_REDUCED_COLS].to_numpy()))
        va_keys = set(map(tuple, va[UNSW_REDUCED_COLS].to_numpy()))
        te_keys = set(map(tuple, te[UNSW_REDUCED_COLS].to_numpy()))

        self.assertEqual(len(tr_keys), len(tr), "Train split has duplicate 12-feature rows")
        self.assertEqual(len(va_keys), len(va), "Val split has duplicate 12-feature rows")
        self.assertEqual(len(te_keys), len(te), "Test split has duplicate 12-feature rows")
        self.assertEqual(len(tr_keys & va_keys), 0, "Train and Val share 12-feature rows")
        self.assertEqual(len(tr_keys & te_keys), 0, "Train and Test share 12-feature rows")
        self.assertEqual(len(va_keys & te_keys), 0, "Val and Test share 12-feature rows")

    def test_rag_matrix_retrieval_with_features_and_grounding_check(self):
        rag = main.rag_engine
        sample_records = [
            {
                "case_id": "UNSW_TR_00001",
                "dataset": "unsw_nb15",
                "input_data": _sample_unsw_event(sttl=31.0, rate=1000.0),
                "attack_label": 0,
                "human_decision": "Normal",
                "embedding": rag.model.encode(["sttl: 31.0, rate: 1000.0"])[0].tolist(),
            },
            {
                "case_id": "UNSW_TR_00002",
                "dataset": "unsw_nb15",
                "input_data": _sample_unsw_event(sttl=254.0, rate=500000.0),
                "attack_label": 1,
                "human_decision": "Attack",
                "embedding": rag.model.encode(["sttl: 254.0, rate: 500000.0"])[0].tolist(),
            },
        ]
        local_rag = RAGEngine(model=rag.model, dataset="unsw_nb15")
        count = local_rag.load_from_records(sample_records)
        self.assertEqual(count, 2)
        self.assertEqual(local_rag.embedding_matrix.shape[0], 2)

        results, mean_sim = local_rag.retrieve(_sample_unsw_event(sttl=31.0, rate=1000.0), top_k=2)
        self.assertEqual(len(results), 2)
        self.assertIn("features", results[0])
        self.assertIn("sttl", results[0]["features"])
        self.assertGreater(mean_sim, 0.0)

        sim_str = f"{results[0]['similarity']:.2f}"
        good_text = f"Case {results[0]['case_id']} ({results[0]['human_decision']}) had similarity {sim_str}."
        bad_text = "Invented case UNSW_TR_99999 had similarity 0.99."
        self.assertTrue(check_explanation_grounding(good_text, results)["is_grounded"])
        bad_chk = check_explanation_grounding(bad_text, results)
        self.assertFalse(bad_chk["is_grounded"])
        self.assertIn("UNSW_TR_99999", bad_chk["ungrounded_case_ids"])

    def test_llm_failure_fallback(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "", "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""}, clear=False):
            expl, status = generate_grounded_explanation("Normal", [], _sample_unsw_event(), 0.12)
            self.assertEqual(status, "unavailable")
            self.assertIn("Explanation unavailable", expl)

    def test_jwt_secret_required_at_startup(self):
        env = os.environ.copy()
        env["JWT_SECRET"] = "short"
        proc = subprocess.run(
            [sys.executable, "-c", "import main"],
            cwd=ROOT_DIR,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("JWT_SECRET", proc.stderr)


class IntegrationAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
        cls.mongo_client = MongoClient(mongo_uri, serverSelectionTimeoutMS=3000)
        cls.mongo_client.admin.command("ping")
        cls.orig_db = main.db
        cls.test_db = cls.mongo_client["trustflow_test_suite"]
        cls.mongo_client.drop_database("trustflow_test_suite")
        main.db = cls.test_db
        main.init_rag_engines(cls.test_db)
        cls.client = TestClient(main.app)

        cls.username = "ci_analyst"
        cls.password = "StrongTestPass!2026"
        r_su = cls.client.post("/signup", json={"username": cls.username, "password": cls.password})
        assert r_su.status_code == 200, r_su.text
        assert r_su.json()["role"] == "analyst"
        r_li = cls.client.post("/login", data={"username": cls.username, "password": cls.password})
        assert r_li.status_code == 200, r_li.text
        cls.headers = {"Authorization": f"Bearer {r_li.json()['access_token']}"}

        # Create admin account in test DB
        cls.admin_user = "ci_admin"
        cls.admin_pw = "AdminTestPass!2026"
        cls.test_db.users.insert_one({
            "username": cls.admin_user,
            "hashed_password": main.get_password_hash(cls.admin_pw),
            "role": "admin",
        })
        r_adm = cls.client.post("/login", data={"username": cls.admin_user, "password": cls.admin_pw})
        assert r_adm.status_code == 200, r_adm.text
        cls.admin_headers = {"Authorization": f"Bearer {r_adm.json()['access_token']}"}

    @classmethod
    def tearDownClass(cls):
        main.db = cls.orig_db
        cls.mongo_client.drop_database("trustflow_test_suite")
        cls.mongo_client.close()

    def test_auth_protections_and_roles(self):
        dup = self.client.post("/signup", json={"username": self.username, "password": self.password})
        self.assertEqual(dup.status_code, 400)
        bad_login = self.client.post("/login", data={"username": self.username, "password": "wrong"})
        self.assertEqual(bad_login.status_code, 401)
        unauth = self.client.get("/metrics")
        self.assertEqual(unauth.status_code, 401)
        bad_tok = self.client.get("/metrics", headers={"Authorization": "Bearer bad.token"})
        self.assertEqual(bad_tok.status_code, 401)

        # Verify /me roles
        self.assertEqual(self.client.get("/me", headers=self.headers).json()["role"], "analyst")
        self.assertEqual(self.client.get("/me", headers=self.admin_headers).json()["role"], "admin")

        # Analysts cannot update thresholds or delete cases
        forb_set = self.client.put("/settings", json={"low_threshold": 0.2, "high_threshold": 0.8}, headers=self.headers)
        self.assertEqual(forb_set.status_code, 403)
        forb_del = self.client.delete("/case/CASE_NONEXISTENT", headers=self.headers)
        self.assertEqual(forb_del.status_code, 403)

    def test_invalid_predict_input_returns_422(self):
        r = self.client.post("/predict", json=_sample_unsw_event(sttl=999.0), headers=self.headers)
        self.assertEqual(r.status_code, 422)

    def test_predict_with_llm_failure_still_succeeds_and_persists(self):
        r_set = self.client.put(
            "/settings",
            json={"low_threshold": 0.05, "high_threshold": 0.95},
            headers=self.admin_headers,
        )
        self.assertEqual(r_set.status_code, 200)

        with patch("main.generate_grounded_explanation", return_value=("Explanation unavailable: simulated failure", "unavailable")):
            with patch("main.apply_calibrator_probs", return_value=np.array([0.50])):
                r = self.client.post("/predict", json=_sample_unsw_event(), headers=self.headers)
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        cid = data["case_id"]
        self.assertEqual(data["dataset"], "unsw_nb15")
        self.assertEqual(data["explanation_status"], "unavailable")
        self.assertEqual(data["routing_decision"], "HUMAN_REVIEW")

        r_det = self.client.get(f"/case/{cid}", headers=self.headers)
        self.assertEqual(r_det.status_code, 200)
        self.assertEqual(r_det.json()["case_id"], cid)

        r_q = self.client.get("/review-queue", headers=self.headers)
        self.assertTrue(any(x["case_id"] == cid for x in r_q.json()))

        r_hd = self.client.post("/human-decision", json={"case_id": cid, "human_decision": "Normal"}, headers=self.headers)
        self.assertEqual(r_hd.status_code, 200)
        self.assertEqual(r_hd.json()["reviewed_by"], self.username)

        # Repeat review is blocked with 409 Conflict
        r_repeat = self.client.post("/human-decision", json={"case_id": cid, "human_decision": "Attack"}, headers=self.admin_headers)
        self.assertEqual(r_repeat.status_code, 409)

        r_q2 = self.client.get("/review-queue", headers=self.headers)
        self.assertFalse(any(x["case_id"] == cid for x in r_q2.json()))

        r_hist = self.client.get("/case-history", headers=self.headers)
        self.assertTrue(
            any(
                x["case_id"] == cid and x["human_decision"] == "Normal" and x.get("reviewed_by") == self.username
                for x in r_hist.json()["data"]
            )
        )

        self.assertEqual(self.client.delete(f"/case/{cid}", headers=self.admin_headers).status_code, 200)

    def test_settings_validation(self):
        bad = self.client.put("/settings", json={"low_threshold": 0.8, "high_threshold": 0.2}, headers=self.admin_headers)
        self.assertEqual(bad.status_code, 400)

        ok = self.client.put("/settings", json={"low_threshold": 0.18, "high_threshold": 0.82}, headers=self.admin_headers)
        self.assertEqual(ok.status_code, 200)
        got = self.client.get("/settings", headers=self.headers).json()
        self.assertAlmostEqual(got["low_threshold"], 0.18)
        self.assertAlmostEqual(got["high_threshold"], 0.82)

    def test_csv_batch_upload_unsw(self):
        df_unsw = pd.DataFrame([_sample_unsw_event(), _sample_unsw_event(sttl=999.0)])
        u_bytes = df_unsw.to_csv(index=False).encode("utf-8")
        r_u = self.client.post(
            "/predict-csv",
            files={"file": ("unsw.csv", u_bytes, "text/csv")},
            headers=self.headers,
        )
        self.assertEqual(r_u.status_code, 200, r_u.text)
        body = r_u.json()
        self.assertTrue(body["persisted"])
        self.assertEqual(body["summary"]["total_rows"], 2)
        self.assertEqual(body["summary"]["valid_rows"], 1)
        self.assertEqual(body["summary"]["invalid_rows"], 1)

        # Persisted CSV row has explanation_status == 'not_generated' and can be explained on demand
        cid = body["results"][0]["case_id"]
        det = self.client.get(f"/case/{cid}", headers=self.headers)
        self.assertEqual(det.status_code, 200)
        self.assertEqual(det.json()["explanation_status"], "not_generated")

        with patch("main.generate_grounded_explanation", return_value=("On-demand grounded explanation.", "available")):
            exp_r = self.client.post(f"/case/{cid}/explain", headers=self.headers)
        self.assertEqual(exp_r.status_code, 200, exp_r.text)
        self.assertEqual(exp_r.json()["explanation_status"], "available")
        self.assertEqual(exp_r.json()["explanation"], "On-demand grounded explanation.")
        self.assertEqual(len(exp_r.json()["similar_cases"]), 5)

        self.assertEqual(self.client.delete(f"/case/{cid}", headers=self.admin_headers).status_code, 200)

        # CSV size limit (413) & row limit (400)
        with patch("main.MAX_CSV_BYTES", 50):
            r_big = self.client.post(
                "/predict-csv",
                files={"file": ("big.csv", u_bytes, "text/csv")},
                headers=self.headers,
            )
            self.assertEqual(r_big.status_code, 413)

        with patch("main.MAX_CSV_ROWS", 1):
            r_rows = self.client.post(
                "/predict-csv",
                files={"file": ("rows.csv", u_bytes, "text/csv")},
                headers=self.headers,
            )
            self.assertEqual(r_rows.status_code, 400)

        r_bad = self.client.post(
            "/predict-csv",
            files={"file": ("bad.csv", b"col1,col2\n1,2\n", "text/csv")},
            headers=self.headers,
        )
        self.assertEqual(r_bad.status_code, 400)

    def test_evaluation_artifacts_and_schemas_endpoints(self):
        r_s = self.client.get("/schemas", headers=self.headers)
        self.assertEqual(r_s.status_code, 200)
        self.assertEqual(r_s.json()["dataset"], "unsw_nb15")
        self.assertEqual(r_s.json()["columns"], UNSW_REDUCED_COLS)

        r_e = self.client.get("/evaluation-artifacts", headers=self.headers)
        self.assertEqual(r_e.status_code, 200)
        self.assertNotIn("demo_metrics", r_e.json())

    def test_predict_unsw_and_all_three_routing_outcomes(self):
        self.assertEqual(
            self.client.put("/settings", json={"low_threshold": 0.20, "high_threshold": 0.75}, headers=self.admin_headers).status_code,
            200,
        )

        created = []
        with patch("main.generate_grounded_explanation", return_value=("Mocked grounded explanation.", "available")):
            with patch("main.apply_calibrator_probs", side_effect=[np.array([0.05]), np.array([0.50]), np.array([0.92])]):
                for expected_route in ("AUTO_CLEAR", "HUMAN_REVIEW", "AUTO_ESCALATE"):
                    res = self.client.post("/predict", json=_sample_unsw_event(), headers=self.headers)
                    self.assertEqual(res.status_code, 200, res.text)
                    body = res.json()
                    created.append(body["case_id"])
                    self.assertEqual(body["routing_decision"], expected_route)

        for cid in created:
            self.assertEqual(self.client.delete(f"/case/{cid}", headers=self.admin_headers).status_code, 200)

    def test_live_grounding_flags_hallucinations_and_passes_valid(self):
        # 1. Hallucinated case ID and score -> flagged False on /predict
        with patch(
            "main.generate_grounded_explanation",
            return_value=("Similar to UNSW_TR_999999 with similarity 0.99.", "available"),
        ):
            r_bad = self.client.post("/predict", json=_sample_unsw_event(), headers=self.headers)
        self.assertEqual(r_bad.status_code, 200, r_bad.text)
        b = r_bad.json()
        self.assertFalse(b["explanation_grounded"])
        self.assertIn("UNSW_TR_999999", b["grounding_check"]["ungrounded_case_ids"])
        self.assertEqual(self.client.delete(f"/case/{b['case_id']}", headers=self.admin_headers).status_code, 200)

        # 2. Grounded response on /case/{id}/explain -> True
        with patch(
            "main.generate_grounded_explanation",
            return_value=("Matched retrieved historical evidence.", "available"),
        ):
            r_ok = self.client.post("/predict", json=_sample_unsw_event(), headers=self.headers)
        self.assertEqual(r_ok.status_code, 200, r_ok.text)
        ok_body = r_ok.json()
        self.assertTrue(ok_body["explanation_grounded"])
        self.assertEqual(ok_body["grounding_check"]["ungrounded_case_ids"], [])
        self.assertEqual(self.client.delete(f"/case/{ok_body['case_id']}", headers=self.admin_headers).status_code, 200)


if __name__ == "__main__":
    unittest.main()
