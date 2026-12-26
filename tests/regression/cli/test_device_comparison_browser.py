# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Exercise the actual report script in headless Chromium when available."""

import json
import shutil
import subprocess

import pytest

from serving_cast.service.device_comparison import render_comparison


@pytest.mark.parametrize("limit", [None, 0, -1, 4, 6])
def test_optimizer_chart_runtime(tmp_path, limit):
    browser = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chrome")
    if not browser:
        pytest.skip("Headless Chrome or Chromium required")
    phase = "mixed" if limit == 6 else "decode"
    page = render_comparison(
        {
            "kind": "optimizer",
            "model": "Qwen",
            "command": "msmodeling inference throughput-optimizer Qwen",
            "devices": ["A"],
            "phases": [phase],
            "limits": {"tpot": limit, "ttft": 10},
            "points": [
                dict(
                    device="A",
                    phase=phase,
                    strategy="TP2",
                    batch=b,
                    latency=ms,
                    throughput=tps,
                    **({"sla_failures": ["TTFT" if b == 2 else "TPOT"]} if limit == 6 else {}),
                )
                for b, ms, tps in [(2, 5, 400), (8, 4, 2000)]
            ],
        }
    )
    probe = """
    <script>
    (()=>{
      const q = selector => document.querySelector(selector);
      q("#modes button:last-child").click();
      const connected = () => Boolean(q('#chart path[fill="none"]'));
      const before = connected();
      q("#connect").click();
      const result = {
        lines: [before, connected()],
        points: document.querySelectorAll("#chart .point").length,
        late: document.querySelectorAll('#chart .point[stroke="#cb4638"]').length,
        statuses: Array.from(document.querySelectorAll("#rows tr"), r => r.lastChild.textContent),
        region: Boolean(q('#chart rect[fill="#e65342"]')),
        guide: q("#guide").textContent.includes("SLA")
      };
      document.body.textContent = JSON.stringify(result);
    })();
    </script>
    """
    source = tmp_path / "report.html"
    source.write_text(page.replace("</html>", probe + "</html>"), encoding="utf-8")
    result = subprocess.run(
        [
            browser,
            "--headless",
            "--disable-background-networking",
            "--no-first-run",
            f"--user-data-dir={tmp_path / 'profile'}",
            "--dump-dom",
            source.as_uri(),
        ],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=30,
    )
    enabled = limit in (4, 6)
    assert json.loads(result.stdout.split("<body>", 1)[1].split("</body>", 1)[0]) == {
        "lines": [True, False],
        "points": 2,
        "late": 2 if limit == 6 else int(enabled),
        "statuses": ["TTFT 超时", "TPOT 超时"]
        if limit == 6
        else (["TPOT 超时", "达标"] if enabled else ["正常", "正常"]),
        "region": enabled,
        "guide": enabled,
    }
