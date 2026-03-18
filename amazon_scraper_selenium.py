from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
from datetime import datetime
import time
import csv
import os

CSV_FILE = "amazon_price_history.csv"
WATCHLIST_FILE = "product_watchlist.txt"

def load_driver():
    options = webdriver.ChromeOptions()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1920,1080")
    options.add_argument("start-maximized")

    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    return driver


def scrape_product(driver, url):
    driver.get(url)
    time.sleep(2.5)  # wait for JS to load

    # TITLE
    try:
        title = driver.find_element(By.ID, "productTitle").text.strip()
    except:
        title = None

    # MULTIPLE PRICE SELECTORS THAT SELENIUM CAN SEE
    price_selectors = [
        "//span[@class='a-price-whole']",
        "//span[@class='a-offscreen']",
        "//span[@id='priceblock_ourprice']",
        "//span[@id='priceblock_dealprice']",
        "//span[@id='price_inside_buybox']",
    ]

    price_raw = None
    for xpath in price_selectors:
        try:
            element = driver.find_element(By.XPATH, xpath)
            price_raw = element.text.strip()
            break
        except:
            pass

    def parse_price(p):
        if not p:
            return None
        p = p.replace("₹", "").replace(",", "").replace(" ", "")
        try:
            return float(p)
        except:
            return None

    price = parse_price(price_raw)

    # RATING
    try:
        rating_raw = driver.find_element(By.XPATH, "//span[@class='a-icon-alt']").text.strip()
    except:
        rating_raw = None

    # REVIEWS
    try:
        reviews_raw = driver.find_element(By.ID, "acrCustomerReviewText").text.strip()
    except:
        reviews_raw = None

    return {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "url": url,
        "title": title,
        "price_raw": price_raw,
        "price": price,
        "rating_raw": rating_raw,
        "reviews_raw": reviews_raw,
    }


def daily_scrape():
    driver = load_driver()

    if not os.path.exists(WATCHLIST_FILE):
        print("❌ Watchlist missing!")
        return

    urls = [u.strip() for u in open(WATCHLIST_FILE).readlines()]

    print("📌 Total URLs:", len(urls))

    scraped = []

    for i, url in enumerate(urls, start=1):
        print(f"[{i}/{len(urls)}] Scraping:", url)
        data = scrape_product(driver, url)
        scraped.append(data)

    driver.quit()

    file_exists = os.path.exists(CSV_FILE)
    with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scraped[0].keys())
        if not file_exists:
            writer.writeheader()
        writer.writerows(scraped)

    print("✅ Saved:", len(scraped), "rows")


if __name__ == "__main__":
    daily_scrape()
