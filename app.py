
import joblib
import pandas as pd

print("기능1. 영화 매출 추정")
print("기능2. 영화 평가 수 추정")
n = input("원하는 기능의 번호를 입력하시오 : ")

if n == "1":
    model = joblib.load("revenue_model.joblib")
    features = joblib.load("revenue_features.joblib")

    print("(평가 수: 1 이상 / 인기도: 0~550 / 제작비: 달러 단위)")
    print("(평균 평점: 0~10 / 상영시간: 분 단위)")
    print("(개봉연도 / 개봉월: 1~12 / 시리즈물 여부: 0~1)")

    values = list(map(float, input(
        "순서대로 8가지 숫자를 입력하시오(띄어쓰기로 구분) : "
    ).split()))

    print("장르 예시: Action, Comedy, Drama, Romance, Horror, Thriller, Animation")
    genre = input("장르를 입력하시오(복수 장르는 쉼표로 구분) : ")

    print("원어 코드 예시: en(영어), ko(한국어), ja(일본어), zh(중국어), fr(프랑스어)")
    language = input("원어 코드를 입력하시오 : ")

    data = pd.DataFrame(0, index=[0], columns=features)

    cols = [
        "vote_count", "popularity", "budget",
        "vote_average", "runtime", "year",
        "month", "collection"
    ]

    data[cols] = [values]

    for g in genre.split(","):
        if "genre_" + g.strip() in features:
            data["genre_" + g.strip()] = 1

    if "lang_" + language in features:
        data["lang_" + language] = 1

    result = model.predict(data)[0]

    print(f"예상 매출액 : {result:,.0f} 달러")


elif n == "2":
    model = joblib.load("vote_count_model.joblib")
    features = joblib.load("vote_count_features.joblib")

    print("(인기도: 0~550 / 제작비: 달러 단위 / 매출액: 달러 단위)")
    print("(평균 평점: 0~10 / 상영시간: 분 단위)")
    print("(개봉연도 / 개봉월: 1~12 / 시리즈물 여부: 0~1)")

    values = list(map(float, input(
        "순서대로 8가지 숫자를 입력하시오(띄어쓰기로 구분) : "
    ).split()))

    print("장르 예시: Action, Comedy, Drama, Romance, Horror, Thriller, Animation")
    genre = input("장르를 입력하시오(복수 장르는 쉼표로 구분) : ")

    print("원어 코드 예시: en(영어), ko(한국어), ja(일본어), zh(중국어), fr(프랑스어)")
    language = input("원어 코드를 입력하시오 : ")

    data = pd.DataFrame(0, index=[0], columns=features)

    cols = [
        "popularity", "budget", "revenue",
        "vote_average", "runtime", "year",
        "month", "collection"
    ]

    data[cols] = [values]

    for g in genre.split(","):
        if "genre_" + g.strip() in features:
            data["genre_" + g.strip()] = 1

    if "lang_" + language in features:
        data["lang_" + language] = 1

    result = model.predict(data)[0]

    print(f"예상 평가 수 : {result:,.0f}개")
