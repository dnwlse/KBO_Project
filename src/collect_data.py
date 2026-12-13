import json
import os
import re
import time
from datetime import date, timedelta

import pandas as pd
import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.koreabaseball.com/Schedule/GameCenter/Main.aspx",
    "Origin": "https://www.koreabaseball.com",
    "X-Requested-With": "XMLHttpRequest",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
}

TEAM_ID = "SS"  # 삼성 라이온즈
SEASON_YEAR = "2024"
START_DATE = date(2024, 3, 23)
END_DATE = date(2024, 10, 5)
OUTPUT_PATH = os.path.join("data", "samsung_2024_games.csv")


def to_int(val, default=0):
    try:
        cleaned = re.sub(r"[^0-9\-]", "", str(val))
        return int(cleaned) if cleaned not in ("", "-") else default
    except Exception:
        return default


def parse_innings(ip_str):
    """'8 1/3', '10', '2/3' 등의 이닝 문자열을 실수(float)로 변환"""
    s = str(ip_str).strip()
    if not s or s == "-":
        return 0.0
    total = 0.0
    for part in s.split():
        if "/" in part:
            num, den = part.split("/")
            total += float(num) / float(den)
        else:
            total += float(part)
    return round(total, 4)


def parse_extra_batting(hitter_table2_raw):
    """arrHitter.table2 타석 결과에서 2루타(2B), 3루타(3B), 희생번트(SH) 개수 추출"""
    doubles, triples, sac_bunts = 0, 0, 0
    if not hitter_table2_raw:
        return doubles, triples, sac_bunts

    data = json.loads(hitter_table2_raw)
    for row_obj in data.get("rows", []):
        for cell in row_obj.get("row", []):
            raw_text = cell.get("Text", "")
            clean = re.sub(r"<[^>]+>", " ", raw_text).replace("&nbsp;", " ")
            tokens = [t.strip() for t in re.split(r"[\s/]+", clean) if t.strip()]
            for tok in tokens:
                if len(tok) >= 2 and tok.endswith("2"):
                    doubles += 1
                elif len(tok) >= 2 and tok.endswith("3"):
                    triples += 1
                elif "희번" in tok or "번희" in tok:
                    sac_bunts += 1
    return doubles, triples, sac_bunts


def parse_team_stats(sb, bs, team_idx):
    """특정 팀(0=원정, 1=홈)의 타격·투구·수비 지표 추출"""
    opp_idx = 1 - team_idx

    # 1) 스코어보드 (R, H, ERR, B)
    sb_t3 = json.loads(sb["table3"])
    sb_row = [c.get("Text", "") for c in sb_t3["rows"][team_idx]["row"]]
    r_score = to_int(sb_row[0])
    err = to_int(sb_row[2])

    # 2) 자팀 타자 박스스코어 (AB, H, RBI, R, BA + 2B, 3B, SH)
    hitter_t3 = json.loads(bs["arrHitter"][team_idx]["table3"])
    h_tfoot = [c.get("Text", "") for c in hitter_t3["tfoot"][0]["row"]]
    ab = to_int(h_tfoot[0])
    hits = to_int(h_tfoot[1])
    rbi = to_int(h_tfoot[2])
    doubles, triples, sac_bunts = parse_extra_batting(bs["arrHitter"][team_idx].get("table2"))

    # 3) 상대팀 투수 합계 = 자팀이 기록한 정확한 타석(PA), 홈런(HR), 4사구(BB), 삼진(SO)
    opp_pitcher_t = json.loads(bs["arrPitcher"][opp_idx]["table"])
    op_tfoot = [c.get("Text", "") for c in opp_pitcher_t["tfoot"][0]["row"]]
    # [TOTAL, 이닝, 타자, 투구수, 타수, 피안타, 홈런, 4사구, 삼진, 실점, 자책, ERA]
    pa = to_int(op_tfoot[2])
    hr = to_int(op_tfoot[6])
    bb = to_int(op_tfoot[7])
    so = to_int(op_tfoot[8])

    # 4) 자팀 투수 합계 (이닝, 투구수, 피안타, 허용4사구, 자책점)
    my_pitcher_t = json.loads(bs["arrPitcher"][team_idx]["table"])
    mp_tfoot = [c.get("Text", "") for c in my_pitcher_t["tfoot"][0]["row"]]
    ip = parse_innings(mp_tfoot[1])
    np = to_int(mp_tfoot[3])
    p_hits = to_int(mp_tfoot[5])
    p_bb = to_int(mp_tfoot[7])
    er = to_int(mp_tfoot[10])

    # 5) 파생 세이버메트릭스 지표 계산 (BA, OBP, SLG, OPS, WHIP)
    singles = max(0, hits - doubles - triples - hr)
    total_bases = singles + (2 * doubles) + (3 * triples) + (4 * hr)

    ba = round(hits / ab, 4) if ab > 0 else 0.0
    obp_denom = pa - sac_bunts
    obp = round((hits + bb) / obp_denom, 4) if obp_denom > 0 else 0.0
    slg = round(total_bases / ab, 4) if ab > 0 else 0.0
    ops = round(obp + slg, 4)
    whip = round((p_hits + p_bb) / ip, 4) if ip > 0 else 0.0

    return {
        "R": r_score,
        "RBI": rbi,
        "PA": pa,
        "AB": ab,
        "H": hits,
        "2B": doubles,
        "3B": triples,
        "HR": hr,
        "BB": bb,
        "SO": so,
        "BA": ba,
        "OBP": obp,
        "SLG": slg,
        "OPS": ops,
        "IP": ip,
        "NP": np,
        "ER": er,
        "ERR": err,
        "WHIP": whip,
    }


def collect_season():
    session = requests.Session()
    session.get(
        "https://www.koreabaseball.com/Schedule/GameCenter/Main.aspx",
        headers={"User-Agent": HEADERS["User-Agent"]},
        timeout=10,
    )

    # 1단계: 2024 정규시즌 삼성 경기 목록 수집
    target_games = []
    seen_ids = set()
    curr = START_DATE

    print("1단계: 2024 정규시즌 삼성 라이온즈 경기 일정 조회 중...")
    while curr <= END_DATE:
        date_str = curr.strftime("%Y%m%d")
        try:
            res = session.post(
                "https://www.koreabaseball.com/ws/Main.asmx/GetKboGameList",
                data={"leId": "1", "srId": "0,1,3,4,5,6,7,8,9", "date": date_str},
                headers=HEADERS,
                timeout=10,
            )
            games = res.json().get("game", [])
            for g in games:
                gid = g.get("G_ID")
                is_regular = str(g.get("SR_ID")) == "0"
                is_samsung = g.get("AWAY_ID") == TEAM_ID or g.get("HOME_ID") == TEAM_ID
                is_finished = str(g.get("GAME_STATE_SC")) == "3"

                if gid and gid not in seen_ids and is_regular and is_samsung and is_finished:
                    seen_ids.add(gid)
                    target_games.append(g)
        except Exception as e:
            print(f"  [경고] {date_str} 일정 조회 실패: {e}")

        curr += timedelta(days=1)
        time.sleep(0.08)

    print(f"-> 총 {len(target_games)}개의 완료된 정규시즌 경기 발견!\n")

    # 2단계: 경기별 박스스코어 수집 및 병합
    records = []
    print("2단계: 경기별 상세 박스스코어 수집 중...")
    for idx, g in enumerate(target_games, start=1):
        gid = g["G_ID"]
        is_home = 1 if g.get("HOME_ID") == TEAM_ID else 0
        my_idx = 1 if is_home else 0
        opp_idx = 1 - my_idx
        opponent = g.get("AWAY_ID") if is_home else g.get("HOME_ID")

        params_game = {
            "leId": "1",
            "srId": "0",
            "seasonId": SEASON_YEAR,
            "gameId": gid,
        }

        try:
            sb = session.post(
                "https://www.koreabaseball.com/ws/Schedule.asmx/GetScoreBoardScroll",
                data=params_game,
                headers=HEADERS,
                timeout=10,
            ).json()

            bs = session.post(
                "https://www.koreabaseball.com/ws/Schedule.asmx/GetBoxScoreScroll",
                data=params_game,
                headers=HEADERS,
                timeout=10,
            ).json()

            my_stats = parse_team_stats(sb, bs, my_idx)
            opp_stats = parse_team_stats(sb, bs, opp_idx)

            # 승패 판정 (1: 승, 0: 패, -1: 무승부)
            if my_stats["R"] > opp_stats["R"]:
                result = 1
            elif my_stats["R"] < opp_stats["R"]:
                result = 0
            else:
                result = -1

            row = {
                "GAME_ID": gid,
                "DATE": g.get("G_DT"),
                "IS_HOME": is_home,
                "OPPONENT": opponent,
                "RESULT": result,
            }
            for k, v in my_stats.items():
                row[k] = v
            for k, v in opp_stats.items():
                row[f"E_{k}"] = v

            records.append(row)

            if idx % 20 == 0 or idx == len(target_games):
                print(f"  진행률: {idx}/{len(target_games)}경기 완료 ({g.get('G_DT')} vs {opponent})")

        except Exception as e:
            print(f"  [오류] {gid} 수집 실패: {e}")

        time.sleep(0.12)

    # 3단계: CSV 저장 및 요약 출력
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\n=== 수집 완료 요약 ===")
    print(f"저장 경로: {OUTPUT_PATH}")
    print(f"데이터 크기: {df.shape[0]}행 x {df.shape[1]}열")
    print("승패 분포 (1=승, 0=패, -1=무):")
    print(df["RESULT"].value_counts().to_dict())
    print("\n상위 3경기 미리보기:")
    print(df[["DATE", "OPPONENT", "IS_HOME", "RESULT", "R", "E_R", "OPS", "E_OPS", "WHIP"]].head(3))


if __name__ == "__main__":
    collect_season()