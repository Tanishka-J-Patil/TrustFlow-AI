"""Phase 6: Unit and integration test suite for TrustFlow AI."""

from __future__ import annotations

import os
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
from trustflow.preprocessing import preprocess_demo_df, transform_unsw_df
from trustflow.rag import RAGEngine, check_explanation_grounding, generate_grounded_explanation
from trustflow.routing import apply_calibrator_probs, route_probability, select_thresholds_or_human_review
from trustflow.schemas import validate_csv_dataframe


def _sample_demo_event(**overrides):
    base = {
        "network_bytes": 5000.0,
        "connection_duration_sec": 120.0,
        "failed_login_count": 0.0,
        "unique_ports_contacted": 1,
        "outbound_connections": 2,
        "unusual_login_hour": 0,
        "payload_size_kb": 15.5,
        "reputation_score": 80.0,
        "previous_incidents": 0,
        "connection_frequency": 0.5,
        "protocol_type": "TCP",
        "is_foreign_location": 0,
    }
    base.update(overrides)
    return base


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

    def test_csv_validation_demo_valid_and_invalid_rows(self):
        valid_row = _sample_demo_event()
        bad_row = _sample_demo_event(failed_login_count=-3, protocol_type="INVALID")
        df = pd.DataFrame([valid_row, bad_row])
        valid_idx, valid_recs, row_errs = validate_csv_dataframe(df, dataset="demo")
        self.assertEqual(valid_idx, [1])
        self.assertEqual(len(valid_recs), 1)
        self.assertEqual(len(row_errs), 1)
        self.assertEqual(row_errs[0]["row_index"], 2)

    def test_csv_validation_missing_columns_raises(self):
        df = pd.DataFrame([{"network_bytes": 100}])
        with self.assertRaises(ValueError):
            validate_csv_dataframe(df, dataset="demo")

    def test_csv_validation_unsw_valid_and_invalid(self):
        df = pd.DataFrame([
            _sample_unsw_event(),
            _sample_unsw_event(sttl=999.0),  # > 255 invalid
        ])
        valid_idx, valid_recs, row_errs = validate_csv_dataframe(df, dataset="unsw_nb15")
        self.assertEqual(valid_idx, [1])
        self.assertEqual(len(valid_recs), 1)
        self.assertEqual(row_errs[0]["row_index"], 2)

    def test_demo_preprocessing_and_calibration(self):
        df = pd.DataFrame([_sample_demo_event()])
        proc = preprocess_demo_df(
            df,
            main.imputation_values,
            main.outlier_bounds,
            for_rf=(main.best_model_name == "Random Forest"),
            expected_columns=main.demo_expected_cols,
        )
        self.assertEqual(len(proc), 1)
        self.assertIn("protocol_type_TCP", proc.columns)

        cal_path = os.path.join(ROOT_DIR, "artifacts", "unsw_nb15", "calibrator.joblib")
        if os.path.exists(cal_path):
            bundle = joblib.load(cal_path)
            cal_probs = apply_calibrator_probs(
                np.array([0.05, 0.50, 0.95]),
                bundle["calibrator"],
                method=bundle["method"],
            )
            self.assertEqual(len(cal_probs), 3)
            self.assertTrue(np.all((cal_probs >= 0.0) & (cal_probs <= 1.0)))

    def test_rag_matrix_retrieval_with_features_and_grounding_check(self):
        rag = main.rag_engine
        sample_records = [
            {
                "case_id": "EVT-1001",
                "input_data": _sample_demo_event(network_bytes=5000.0),
                "attack_label": 0,
                "human_decision": "Normal",
                "embedding": rag.model.encode(["network_bytes: 5000.0, protocol_type: TCP"])[0].tolist(),
            },
            {
                "case_id": "EVT-1002",
                "input_data": _sample_demo_event(network_bytes=999999.0, failed_login_count=40),
                "attack_label": 1,
                "human_decision": "Attack",
                "embedding": rag.model.encode(["network_bytes: 999999.0, failed_login_count: 40"])[0].tolist(),
            },
        ]
        local_rag = RAGEngine(model=rag.model, dataset="demo")
        count = local_rag.load_from_records(sample_records)
        self.assertEqual(count, 2)
        self.assertEqual(local_rag.embedding_matrix.shape[0], 2)

        results, mean_sim = local_rag.retrieve(_sample_demo_event(network_bytes=5000.0), top_k=2)
        self.assertEqual(len(results), 2)
        self.assertIn("features", results[0])
        self.assertIn("network_bytes", results[0]["features"])
        self.assertGreater(mean_sim, 0.0)

        # Grounding check pass vs fail
        sim_str = f"{results[0]['similarity']:.2f}"
        good_text = f"Case {results[0]['case_id']} ({results[0]['human_decision']}) had similarity {sim_str}."
        bad_text = "Invented case EVT-999999 had similarity 0.99."
        self.assertTrue(check_explanation_grounding(good_text, results)["is_grounded"])
        bad_chk = check_explanation_grounding(bad_text, results)
        self.assertFalse(bad_chk["is_grounded"])
        self.assertIn("EVT-999999", bad_chk["ungrounded_case_ids"])

    def test_llm_failure_fallback(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "", "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""}, clear=False):
            expl, status = generate_grounded_explanation("Normal", [], _sample_demo_event(), 0.12)
            self.assertEqual(status, "unavailable")
            self.assertIn("Explanation unavailable", expl)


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

        # Signup & login
        cls.username = "ci_analyst"
        cls.password = "StrongTestPass!2026"
        r_su = cls.client.post("/signup", json={"username": cls.username, "password": cls.password})
        assert r_su.status_code == 200, r_su.text
        r_li = cls.client.post("/login", data={"username": cls.username, "password": cls.password})
        assert r_li.status_code == 200, r_li.text
        cls.headers = {"Authorization": f"Bearer {r_li.json()['access_token']}"}

    @classmethod
    def tearDownClass(cls):
        main.db = cls.orig_db
        cls.mongo_client.drop_database("trustflow_test_suite")
        cls.mongo_client.close()

    def test_auth_protections(self):
        dup = self.client.post("/signup", json={"username": self.username, "password": self.password})
        self.assertEqual(dup.status_code, 400)
        bad_login = self.client.post("/login", data={"username": self.username, "password": "wrong"})
        self.assertEqual(bad_login.status_code, 401)
        unauth = self.client.get("/metrics")
        self.assertEqual(unauth.status_code, 401)
        bad_tok = self.client.get("/metrics", headers={"Authorization": "Bearer bad.token"})
        self.assertEqual(bad_tok.status_code, 401)

    def test_invalid_predict_input_returns_422(self):
        r = self.client.post("/predict", json=_sample_demo_event(failed_login_count=-1), headers=self.headers)
        self.assertEqual(r.status_code, 422)

    def test_predict_with_llm_failure_still_succeeds_and_persists(self):
        # Set demo thresholds explicitly to force HUMAN_REVIEW on a mid-range prediction
        r_set = self.client.put(
            "/settings",
            json={"dataset": "demo", "low_threshold": 0.05, "high_threshold": 0.95},
            headers=self.headers,
        )
        self.assertEqual(r_set.status_code, 200)

        with patch("main.generate_grounded_explanation", return_value=("Explanation unavailable: simulated failure", "unavailable")):
            r = self.client.post("/predict", json=_sample_demo_event(), headers=self.headers)
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        cid = data["case_id"]
        self.assertEqual(data["explanation_status"], "unavailable")
        self.assertEqual(data["routing_decision"], "HUMAN_REVIEW")

        # Persisted in DB and fetchable via /case/{cid}
        r_det = self.client.get(f"/case/{cid}", headers=self.headers)
        self.assertEqual(r_det.status_code, 200)
        self.assertEqual(r_det.json()["case_id"], cid)

        # Visible in review queue, then submit human decision
        r_q = self.client.get("/review-queue", headers=self.headers)
        self.assertTrue(any(x["case_id"] == cid for x in r_q.json()))

        r_hd = self.client.post("/human-decision", json={"case_id": cid, "human_decision": "Normal"}, headers=self.headers)
        self.assertEqual(r_hd.status_code, 200)

        # Verify removed from pending review queue and saved in case history
        r_q2 = self.client.get("/review-queue", headers=self.headers)
        self.assertFalse(any(x["case_id"] == cid for x in r_q2.json()))

        r_hist = self.client.get("/case-history", headers=self.headers)
        self.assertTrue(any(x["case_id"] == cid and x["human_decision"] == "Normal" for x in r_hist.json()["data"]))

        # Delete cleanup
        self.assertEqual(self.client.delete(f"/case/{cid}", headers=self.headers).status_code, 200)

    def test_settings_validation(self):
        bad = self.client.put("/settings", json={"low_threshold": 0.8, "high_threshold": 0.2}, headers=self.headers)
        self.assertEqual(bad.status_code, 400)

        # Per-dataset settings isolation (unsw_nb15 vs demo)
        r_u = self.client.put(
            "/settings",
            json={"dataset": "unsw_nb15", "low_threshold": 0.18, "high_threshold": 0.82},
            headers=self.headers,
        )
        r_d = self.client.put(
            "/settings",
            json={"dataset": "demo", "low_threshold": 0.0, "high_threshold": 1.0},
            headers=self.headers,
        )
        self.assertEqual(r_u.status_code, 200)
        self.assertEqual(r_d.status_code, 200)

        g_u = self.client.get("/settings?dataset=unsw_nb15", headers=self.headers).json()
        g_d = self.client.get("/settings?dataset=demo", headers=self.headers).json()
        self.assertAlmostEqual(g_u["low_threshold"], 0.18)
        self.assertAlmostEqual(g_u["high_threshold"], 0.82)
        self.assertAlmostEqual(g_d["low_threshold"], 0.0)
        self.assertAlmostEqual(g_d["high_threshold"], 1.0)

    def test_csv_batch_upload_demo_and_unsw(self):
        # Demo CSV with 1 valid + 1 invalid row
        df_demo = pd.DataFrame([_sample_demo_event(), _sample_demo_event(reputation_score=500.0)])
        csv_bytes = df_demo.to_csv(index=False).encode("utf-8")
        r = self.client.post(
            "/predict-csv?dataset=demo",
            files={"file": ("events.csv", csv_bytes, "text/csv")},
            headers=self.headers,
        )
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["summary"]["total_rows"], 2)
        self.assertEqual(body["summary"]["valid_rows"], 1)
        self.assertEqual(body["summary"]["invalid_rows"], 1)

        # Missing columns -> 400
        r_bad = self.client.post(
            "/predict-csv?dataset=demo",
            files={"file": ("bad.csv", b"col1,col2\n1,2\n", "text/csv")},
            headers=self.headers,
        )
        self.assertEqual(r_bad.status_code, 400)

        # UNSW-NB15 CSV if artifacts exist
        if main.unsw_artifacts.get("available"):
            df_unsw = pd.DataFrame([_sample_unsw_event(), _sample_unsw_event(sttl=254.0, rate=500000.0)])
            u_bytes = df_unsw.to_csv(index=False).encode("utf-8")
            r_u = self.client.post(
                "/predict-csv?dataset=unsw_nb15",
                files={"file": ("unsw.csv", u_bytes, "text/csv")},
                headers=self.headers,
            )
            self.assertEqual(r_u.status_code, 200, r_u.text)
            self.assertEqual(r_u.json()["summary"]["valid_rows"], 2)

    def test_evaluation_artifacts_and_schemas_endpoints(self):
        r_s = self.client.get("/schemas", headers=self.headers)
        self.assertEqual(r_s.status_code, 200)
        self.assertIn("demo", r_s.json())
        self.assertIn("unsw_nb15", r_s.json())

        r_e = self.client.get("/evaluation-artifacts", headers=self.headers)
        self.assertEqual(r_e.status_code, 200)

    def test_predict_unsw_and_all_three_routing_outcomes(self):
        if not main.unsw_artifacts.get("available"):
            self.skipTest("UNSW-NB15 artifacts not generated")

        # Set routing thresholds (0.20 / 0.75)
        self.assertEqual(
            self.client.put("/settings", json={"low_threshold": 0.20, "high_threshold": 0.75}, headers=self.headers).status_code,
            200,
        )

        # Probe with realistic low-risk, ambiguous, and high-risk UNSW-NB15 payloads via mocked calibrated probs
        created = []
        with patch("main.generate_grounded_explanation", return_value=("Mocked grounded explanation.", "available")):
            with patch("main.apply_calibrator_probs", side_effect=[np.array([0.05]), np.array([0.50]), np.array([0.92])]):
                for expected_route in ("AUTO_CLEAR", "HUMAN_REVIEW", "AUTO_ESCALATE"):
                    res = self.client.post("/predict-unsw", json=_sample_unsw_event(), headers=self.headers)
                    self.assertEqual(res.status_code, 200, res.text)
                    body = res.json()
                    created.append(body["case_id"])
                    self.assertEqual(body["routing_decision"], expected_route)

        for cid in created:
            self.assertEqual(self.client.delete(f"/case/{cid}", headers=self.headers).status_code, 200)


if __name__ == "__main__":
    unittest.main()
