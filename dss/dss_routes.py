from turtle import pd
from flask import Blueprint, jsonify, send_from_directory
from flask_mysqldb import MySQL
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
import numpy as np
from collections import defaultdict
import calendar
from pygsp import filters
import pygsp as gsp
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import pyDecision
import random
from sklearn.cluster import KMeans
import ahpy
from fpdf import FPDF
import os


from fahp_custom import fahp

dss_bp = Blueprint('dss', __name__)
mysql = None

def init_dss_routes(app, mysql_instance):
    global mysql
    mysql = mysql_instance
    app.register_blueprint(dss_bp)


@dss_bp.route('/dss/test', methods=['GET'])
def test_dss():
    return jsonify({"message": "DSS Blueprint Working!"})


#Decision Support System (DSS) Analysis
@dss_bp.route("/dss", methods=['GET'])
def decision_support_system_advanced():
    try:
        conn = mysql.connection
        cursor = conn.cursor()

        # STEP 1: Query with comprehensive historical data including daily, weekly, monthly sales
        query = """
            SELECT 
                oi.product_id,
                p.product_name,
                p.cost_price AS unit_cost_price,
                p.price AS unit_selling_price,
                SUM(oi.quantity) AS total_quantity,
                SUM(oi.quantity * p.cost_price) AS total_cost,
                SUM(oi.quantity * oi.unit_price) AS total_revenue,
                COUNT(DISTINCT o.order_id) AS total_orders,
                MIN(o.order_date) AS first_sale_date,
                MAX(o.order_date) AS last_sale_date,
                AVG(oi.unit_price) AS avg_unit_price,
                -- Daily sales (last 30 days)
                COALESCE((
                    SELECT SUM(oi2.quantity) 
                    FROM order_items oi2 
                    JOIN orders o2 ON oi2.order_id = o2.order_id 
                    WHERE oi2.product_id = oi.product_id 
                    AND o2.order_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY)
                ), 0) AS daily_sales_30,
                -- Weekly sales (last 4 weeks)
                COALESCE((
                    SELECT SUM(oi2.quantity) 
                    FROM order_items oi2 
                    JOIN orders o2 ON oi2.order_id = o2.order_id 
                    WHERE oi2.product_id = oi.product_id 
                    AND o2.order_date >= DATE_SUB(CURDATE(), INTERVAL 28 DAY)
                ), 0) AS weekly_sales_4,
                -- Monthly sales (last 3 months)
                COALESCE((
                    SELECT SUM(oi2.quantity) 
                    FROM order_items oi2 
                    JOIN orders o2 ON oi2.order_id = o2.order_id 
                    WHERE oi2.product_id = oi.product_id 
                    AND o2.order_date >= DATE_SUB(CURDATE(), INTERVAL 90 DAY)
                ), 0) AS monthly_sales_3
            FROM order_items oi
            JOIN products p ON oi.product_id = p.product_id
            JOIN orders o ON oi.order_id = o.order_id
            WHERE o.order_date >= '2024-01-01'  -- Use all historical data
            GROUP BY oi.product_id, p.product_name, p.cost_price, p.price
            ORDER BY total_revenue DESC
        """
        cursor.execute(query)
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]

        results = [dict(zip(columns, row)) for row in rows]

        if not results:
            return jsonify({"error": "No data found."}), 404

        import numpy as np
        from sklearn.cluster import KMeans

        # Convert all quantities to float to avoid decimal/float conflicts
        quantities = [float(item["total_quantity"]) for item in results]
        quantity_array = np.array(quantities).reshape(-1, 1)

        # STEP 2: KMeans
        if len(quantities) >= 3:
            kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
            labels = kmeans.fit_predict(quantity_array)

            centers = kmeans.cluster_centers_.flatten()
            sorted_centers = sorted((center, idx) for idx, center in enumerate(centers))
            demand_mapping = {
                idx: level for level, (_, idx) in zip(["Low", "Medium", "High"], sorted_centers)
            }
        else:
            labels = [0 for _ in quantity_array]
            demand_mapping = {0: "Low"}

        formatted_results = []
        for item, label in zip(results, labels):
            # Convert all decimal values to float to avoid type conflicts
            cost_price = float(item["unit_cost_price"])
            selling_price = float(item["unit_selling_price"])
            total_cost = float(item["total_cost"])
            total_revenue = float(item["total_revenue"])
            quantity_sold = float(item["total_quantity"])

            # Calculate profit margin and ensure it's positive and capped at 100%
            profit_margin = ((total_revenue - total_cost) / total_revenue * 100) if total_revenue > 0 else 0.0
            # If profit margin is negative, make it positive (absolute value)
            if profit_margin < 0:
                profit_margin = abs(profit_margin)
            # Cap profit margin at 100% maximum
            if profit_margin > 100:
                profit_margin = 100.0
            
            demand_level = demand_mapping.get(label, "Low")

            # Get new sales metrics and convert to float
            daily_sales_30 = float(item.get("daily_sales_30", 0))
            weekly_sales_4 = float(item.get("weekly_sales_4", 0))
            monthly_sales_3 = float(item.get("monthly_sales_3", 0))
            
            # Calculate additional metrics from historical data
            total_orders = int(item.get("total_orders", 0))
            first_sale_date = item.get("first_sale_date")
            last_sale_date = item.get("last_sale_date")
            avg_unit_price = float(item.get("avg_unit_price", 0))
            
            # Calculate sales velocity (units per month based on total quantity and date range)
            if first_sale_date and last_sale_date:
                date_diff = (last_sale_date - first_sale_date).days
                sales_velocity = round(quantity_sold / max(date_diff / 30.0, 1.0), 2) if date_diff > 0 else 0.0
            else:
                sales_velocity = 0.0
            
            days_since_last_sale = (datetime.now() - last_sale_date).days if last_sale_date else 0
            
            # ========== PROFIT MARGIN KPIs ==========
            
            # 1. Gross Margin Percent
            # Formula: [(total revenue – cost of goods sold) / total revenue] x 100
            gross_margin_percent = ((total_revenue - total_cost) / total_revenue * 100) if total_revenue > 0 else 0.0
            # Convert negative to positive and cap at 100%
            if gross_margin_percent < 0:
                gross_margin_percent = abs(gross_margin_percent)
            if gross_margin_percent > 100:
                gross_margin_percent = 100.0
            
            # 2. Inventory Turnover Rate
            # Formula: cost of goods sold / average inventory
            # Average inventory = (current stock + avg monthly units) / 2
            avg_monthly_units = (daily_sales_30 / 30.0) if daily_sales_30 > 0 else 0.0
            avg_inventory_units = (quantity_sold + avg_monthly_units) / 2.0
            avg_inventory_cost = avg_inventory_units * cost_price
            
            inventory_turnover_rate = (total_cost / avg_inventory_cost) if avg_inventory_cost > 0 else 0.0
            # Convert negative to positive
            if inventory_turnover_rate < 0:
                inventory_turnover_rate = abs(inventory_turnover_rate)
            
            # 3. Gross Margin by Product
            # Formula: [(net sales – cost of goods sold) / net sales] x 100
            # net sales = total revenue from this product
            gross_margin_by_product = ((total_revenue - total_cost) / total_revenue * 100) if total_revenue > 0 else 0.0
            # Convert negative to positive and cap at 100%
            if gross_margin_by_product < 0:
                gross_margin_by_product = abs(gross_margin_by_product)
            if gross_margin_by_product > 100:
                gross_margin_by_product = 100.0
            
            # 4. Gross Margin Return on Investment
            # Formula: gross margin / average inventory cost
            gross_margin = total_revenue - total_cost
            gross_margin_roi = (gross_margin / avg_inventory_cost) if avg_inventory_cost > 0 else 0.0
            # Convert negative to positive
            if gross_margin_roi < 0:
                gross_margin_roi = abs(gross_margin_roi)
            
            formatted_results.append({
                "product_name": item["product_name"],
                "cost_price": f"Rs. {cost_price:.2f}",
                "selling_price": f"Rs. {selling_price:.2f}",
                "profit_margin": f"{profit_margin:.2f}%",
                "demand_level": demand_level,
                "quantity_sold": f"{quantity_sold} units",
                "total_orders": total_orders,
                "daily_sales_30": f"{daily_sales_30} units",
                "weekly_sales_4": f"{weekly_sales_4} units", 
                "monthly_sales_3": f"{monthly_sales_3} units",
                "sales_velocity": f"{sales_velocity} units/month",
                "first_sale_date": first_sale_date.strftime("%Y-%m-%d") if first_sale_date else "N/A",
                "last_sale_date": last_sale_date.strftime("%Y-%m-%d") if last_sale_date else "N/A",
                "avg_unit_price": f"Rs. {avg_unit_price:.2f}",
                "days_since_last_sale": days_since_last_sale,
                "data_quality": "High" if sales_velocity > 10 else "Medium" if sales_velocity > 5 else "Low",
                # ========== NEW PROFIT MARGIN KPIs ==========
                "gross_margin_percent": f"{gross_margin_percent:.2f}%",
                "inventory_turnover_rate": f"{inventory_turnover_rate:.4f}",
                "gross_margin_by_product": f"{gross_margin_by_product:.2f}%",
                "gross_margin_roi": f"{gross_margin_roi:.4f}"
            })

            # STEP 3: INSERT or UPDATE
            cursor.execute("SELECT record_id FROM profit_records WHERE product_id = %s", (item["product_id"],))
            existing_record = cursor.fetchone()

            if existing_record:
                cursor.execute("""
                    UPDATE profit_records
                    SET product_name = %s,
                        cost_price = %s,
                        selling_price = %s,
                        profit_margin = %s,
                        demand_level = %s
                    WHERE product_id = %s
                """, (
                    item["product_name"],
                    cost_price,
                    selling_price,
                    profit_margin,
                    demand_level,
                    item["product_id"]
                ))
            else:
                cursor.execute("""
                    INSERT INTO profit_records 
                    (product_id, product_name, cost_price, selling_price, profit_margin, demand_level) 
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                    product_name = VALUES(product_name),
                    cost_price = VALUES(cost_price),
                    selling_price = VALUES(selling_price),
                    profit_margin = VALUES(profit_margin),
                    demand_level = VALUES(demand_level)
                """, (
                    item["product_id"],
                    item["product_name"],
                    cost_price,
                    selling_price,
                    profit_margin,
                    demand_level
                ))

        conn.commit()
        return jsonify({"results": formatted_results}), 200

    except Exception as e:
        conn.rollback()
        return jsonify({"error": str(e)}), 500






# Expiry alerts
@dss_bp.route('/expiry_alerts', methods=['GET'])
def expiry_alerts():
    current_date = datetime.now().date()

    high_demand_threshold = 50
    low_demand_threshold = 0

    try:
        conn = mysql.connection
        cursor = conn.cursor()

        # ✅ Include image_path from DB
        cursor.execute("""
            SELECT product_id, product_name, expiry_date, stock_quantity, image_path, cost_price
            FROM products
            WHERE expiry_date > %s
            ORDER BY expiry_date ASC
        """, (current_date,))
        
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        products = [dict(zip(columns, row)) for row in rows]

        result = []

        for row in products:
            product_id = row['product_id']
            product_name = row['product_name']
            expiry_date = row['expiry_date']
            stock_quantity = row['stock_quantity']
            image_path = row['image_path']

            # ✅ Clean image URL
            if image_path:
                if image_path.lower().startswith('http'):  
                    image_url = image_path  # Already full URL
                elif image_path.startswith('/pictures/'):
                    image_url = image_path  # Already correct path
                else:
                    image_url = f"/pictures/{image_path}"  # Only filename
            else:
                image_url = None

            if isinstance(expiry_date, datetime):
                expiry_datetime = expiry_date
            else:
                expiry_datetime = datetime.combine(expiry_date, datetime.min.time())

            time_to_expiry = (expiry_datetime - datetime.now()).days

            # Fetch sales data in last 30 days
            cursor.execute("""
                SELECT SUM(oi.quantity) AS total_sales
                FROM order_items oi
                JOIN orders o ON oi.order_id = o.order_id
                WHERE oi.product_id = %s
                AND o.order_date >= %s
            """, (product_id, current_date - timedelta(days=30)))
            
            sales_data = cursor.fetchone()
            total_sales = sales_data[0] if sales_data[0] else 0

            demand = "High" if total_sales >= high_demand_threshold else "Low"

            total_sales = float(total_sales)
            time_to_expiry = float(time_to_expiry)

            # Priority Score
            priority_score = (total_sales * 1) + (time_to_expiry * 0.5)

            # Expiry Alert Level
            if time_to_expiry <= 7.0:
                expiry_alert = 'Urgent (Within 1 Week)'
            elif time_to_expiry <= 30.0:
                expiry_alert = 'Warning (Within 1 Month)'
            else:
                expiry_alert = 'Normal'

            result.append({
                'product_id': product_id,
                'product_name': product_name,
                'expiry_date': expiry_datetime.strftime('%Y-%m-%d'),
                'time_to_expiry': time_to_expiry,
                'demand': demand,
                'priority_score': round(priority_score, 2),
                'expiry_alert': expiry_alert,
                'image_url': image_url
            })

        result.sort(key=lambda x: x['priority_score'], reverse=True)

        cursor.close()
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Error: {str(e)}"}), 500


# ============== REPORT GENERATION HELPERS & ENDPOINTS ==============
def _generate_pdf_report(title: str, columns: list, rows: list, col_widths: list | None = None) -> str:
    os.makedirs('reports', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{title.replace(' ', '_').lower()}_{timestamp}.pdf"
    path = os.path.join('reports', filename)

    class ReportPDF(FPDF):
        def header(self):
            # Skip header on the very first page (we will render custom title + header)
            if getattr(self, 'skip_first_header', False):
                # Reset the flag so next pages will render header
                self.skip_first_header = False
                return
            # Render table header on subsequent pages
            self.set_font("Arial", "B", 10)
            self.set_fill_color(240, 248, 255)
            self.set_x(self.l_margin)
            for i, col in enumerate(self.columns):
                width = self.col_widths[i]
                self.cell(width, 8, str(col)[:40], border=1, align='C', fill=True)
            self.ln(8)

    pdf = ReportPDF(orientation='L', unit='mm', format='A4')
    pdf.skip_first_header = True
    # Determine effective width for dynamic column sizing
    pdf.set_auto_page_break(auto=True, margin=15)
    effective_width = pdf.w - pdf.l_margin - pdf.r_margin
    if not col_widths:
        col_widths = [max(25, int(effective_width / max(1, len(columns)))) for _ in columns]
    pdf.columns = columns
    pdf.col_widths = col_widths
    pdf.add_page()

    # Header
    pdf.set_font("Arial", "B", 16)
    pdf.set_text_color(19, 139, 168)
    pdf.cell(0, 10, f"{title}", ln=True, align="C")
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 8, datetime.now().strftime("Generated on %d %b %Y %H:%M"), ln=True, align="C")
    pdf.ln(4)

    # Table Header (first page)
    pdf.set_font("Arial", "B", 10)
    pdf.set_fill_color(240, 248, 255)
    pdf.set_x(pdf.l_margin)
    for i, col in enumerate(columns):
        pdf.cell(col_widths[i], 8, str(col)[:40], border=1, align='C', fill=True)
    pdf.ln(8)

    # Table Rows with robust wrapping and page-break handling
    pdf.set_font("Arial", "", 9)
    line_height = 6
    

    def nb_lines_for_text(w: float, txt: str) -> int:
        if not txt:
            return 1
        txt = str(txt).replace('\r', '')
        parts = txt.split('\n')
        total_lines = 0
        space_w = pdf.get_string_width(' ')
        for part in parts:
            if part == '':
                total_lines += 1
                continue
            words = part.split(' ')
            line_w = 0.0
            lines = 1
            for idx, word in enumerate(words):
                ww = pdf.get_string_width(word)
                add_w = ww if idx == 0 else ww + space_w
                if line_w + add_w <= w:
                    line_w += add_w
                else:
                    lines += 1
                    line_w = ww  # start new line with current word
            total_lines += max(1, lines)
        return total_lines

    for row in rows:
        # Compute row height by max number of lines across cells
        max_lines = 1
        for i, col in enumerate(row):
            lines = nb_lines_for_text(col_widths[i], '' if col is None else str(col))
            if lines > max_lines:
                max_lines = lines
        row_height = line_height * max_lines

        # Page break if row won't fit
        if pdf.get_y() + row_height > pdf.page_break_trigger:
            pdf.add_page()
        pdf.set_x(pdf.l_margin)
        y_top = pdf.get_y()

        # Draw each cell: bordered rectangle for full row height + wrapped text inside
        for i, col in enumerate(row):
            x_left = pdf.get_x()
            w = col_widths[i]
            # Border rect for consistent row height
            pdf.rect(x_left, y_top, w, row_height)
            # Print text with wrapping
            text = '' if col is None else str(col)
            pdf.multi_cell(w, line_height, text, border=0)
            # Move to right cell
            pdf.set_xy(x_left + w, y_top)

        # Move to next row
        pdf.set_xy(pdf.l_margin, y_top + row_height)

    pdf.output(path)
    return path


@dss_bp.route('/dss/download_report/<filename>', methods=['GET'])
def download_report(filename):
    try:
        return send_from_directory('reports', filename, as_attachment=True)
    except Exception as e:
        return jsonify({"error": str(e)}), 404


@dss_bp.route('/dss/report/expiry', methods=['GET'])
def report_expiry():
    try:
        conn = mysql.connection
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT product_id, product_name, expiry_date, stock_quantity
            FROM products
            WHERE expiry_date IS NOT NULL
            ORDER BY expiry_date ASC
            """
        )
        rows = cursor.fetchall()
        pdf_path = _generate_pdf_report(
            title='Expiry Report',
            columns=['Product ID', 'Product Name', 'Expiry Date', 'Stock'],
            rows=rows
        )
        cursor.close()
        return jsonify({"pdf_url": f"/dss/download_report/{os.path.basename(pdf_path)}"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@dss_bp.route('/dss/report/restock', methods=['GET'])
def report_restock():
    try:
        conn = mysql.connection
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT product_id, current_stock, predicted_restock_date, recommended_quantity
            FROM restock_prediction
            ORDER BY predicted_restock_date ASC
            """
        )
        rows = cursor.fetchall()
        pdf_path = _generate_pdf_report(
            title='Restock Prediction Report',
            columns=['Product ID', 'Current Stock', 'Predicted Restock Date', 'Recommended Qty'],
            rows=rows
        )
        cursor.close()
        return jsonify({"pdf_url": f"/dss/download_report/{os.path.basename(pdf_path)}"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@dss_bp.route('/dss/report/seasonal', methods=['GET'])
def report_seasonal():
    try:
        conn = mysql.connection
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT product_id, year, season_type, predicted_demand, forecast_accuracy, peak_season_date
            FROM seasonal_forecasts
            ORDER BY year DESC, peak_season_date DESC
            """
        )
        rows = cursor.fetchall()
        
        # Clean data to prevent encoding issues
        cleaned_rows = []
        for row in rows:
            cleaned_row = []
            for cell in row:
                if isinstance(cell, str):
                    # Remove problematic characters and replace with safe alternatives
                    cleaned_cell = cell.replace('–', '-').replace('—', '-').replace('…', '...')
                    cleaned_cell = cleaned_cell.encode('latin-1', errors='replace').decode('latin-1')
                else:
                    cleaned_cell = cell
                cleaned_row.append(cleaned_cell)
            cleaned_rows.append(cleaned_row)
        
        pdf_path = _generate_pdf_report(
            title='Seasonal Forecast Report',
            columns=['Product ID', 'Year', 'Season Type', 'Predicted Demand', 'Forecast Accuracy', 'Peak Season'],
            rows=cleaned_rows
        )
        cursor.close()
        return jsonify({"pdf_url": f"/dss/download_report/{os.path.basename(pdf_path)}"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@dss_bp.route('/dss/report/customer-patterns', methods=['GET'])
def report_customer_patterns():
    try:
        conn = mysql.connection
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT 
                customer_id,
                product_name,
                MAX(product_sales) AS product_sales,
                MAX(gross_margin) AS gross_margin,
                MAX(purchase_frequency) AS purchase_frequency,
                MAX(next_predicted_purchase_date) AS next_predicted_purchase_date
            FROM customer_purchase_patterns
            GROUP BY customer_id, product_name
            ORDER BY MAX(next_predicted_purchase_date) DESC
            """
        )
        rows = cursor.fetchall()
        pdf_path = _generate_pdf_report(
            title='Customer Purchase Patterns Report',
            columns=['Customer ID', 'Products', 'Product Sales (PKR)', 'Gross Margin %', 'Frequency', 'Next Purchase'],
            rows=rows,
            col_widths=[25, 120, 35, 30, 25, 35]
        )
        cursor.close()
        return jsonify({"pdf_url": f"/dss/download_report/{os.path.basename(pdf_path)}"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500



@dss_bp.route('/dss/report/smart-recommendations', methods=['GET'])
def report_smart_recommendations():
    try:
        conn = mysql.connection
        cursor = conn.cursor()

        cleaned_rows = []

        # Pehle try karte hain stored table se fetch karna
        try:
            cursor.execute("""
                SELECT DISTINCT product_id, product_name, total_sales, gross_sales, gross_margin,
                                inventory_turnover_rate, rank, recommendation
                FROM smart_recommendations
                GROUP BY product_id, product_name, total_sales, gross_sales, gross_margin,
                         inventory_turnover_rate, rank, recommendation
                ORDER BY rank ASC, gross_margin DESC
                LIMIT 100
            """)
            rows = cursor.fetchall()

            seen = set()
            for row in rows:
                try:
                    product_id, product_name, total_sales, gross_sales, gross_margin, itr, rank, recommendation = row

                    # Skip duplicates
                    if product_id in seen:
                        continue
                    seen.add(product_id)

                    cleaned_row = [
                        str(product_id or "N/A"),
                        str(product_name or "Unknown")[:50],
                        str(int(total_sales or 0)),
                        f"{float(gross_sales or 0):.2f}",
                        f"{gross_margin:.2f}%",
                        f"{float(itr or 0):.2f}",
                        str(int(rank or 0)),
                        str(recommendation or "No Recommendation")
                    ]
                    cleaned_rows.append(cleaned_row)
                except Exception as row_error:
                    print(f"Debug: Error processing stored row {row}: {row_error}")
                    cleaned_rows.append([
                        "Error", "Data Error", "0", "0.00", "0.00%", "0.00", "0", "Processing Error"
                    ])

        except Exception as table_error:
            print(f"Debug: Smart recommendations table error: {table_error}")
            # Agar stored table nahi mila to live data use karo
            cursor.execute("""
                SELECT p.product_id, p.product_name,
                       COALESCE(SUM(oi.quantity), 0) AS total_sales,
                       COALESCE(SUM(oi.unit_price * oi.quantity), 0) AS gross_sales,
                       COALESCE(SUM(p.cost_price * oi.quantity), 0) AS cogs
                FROM products p
                LEFT JOIN order_items oi ON p.product_id = oi.product_id
                LEFT JOIN orders o ON oi.order_id = o.order_id
                GROUP BY p.product_id, p.product_name, p.cost_price
                ORDER BY gross_sales DESC
                LIMIT 100
            """)
            rows = cursor.fetchall()

            seen = set()
            for row in rows:
                try:
                    product_id, product_name, total_sales, gross_sales, cogs = row
                    if product_id in seen:
                        continue
                    seen.add(product_id)

                    gross_margin = 0.0
                    if gross_sales and gross_sales > 0:
                        gross_margin = ((gross_sales - (cogs or 0)) / gross_sales) * 100

                    cleaned_row = [
                        str(product_id or "N/A"),
                        str(product_name or "Unknown")[:50],
                        str(int(total_sales or 0)),
                        f"{float(gross_sales or 0):.2f}",
                        f"{gross_margin:.2f}%",
                        "N/A",
                        "N/A",
                        "Live Data Generated"
                    ]
                    cleaned_rows.append(cleaned_row)
                except Exception as row_error:
                    print(f"Debug: Error processing live row {row}: {row_error}")
                    cleaned_rows.append([
                        "Error", "Data Error", "0", "0.00", "0.00%", "N/A", "N/A", "Processing Error"
                    ])

        if not cleaned_rows:
            cleaned_rows = [[
                "N/A", "No Data Available", "0", "0.00", "0.00%", "N/A", "N/A", "No recommendations available"
            ]]

        # Verify all rows have 8 columns
        expected_columns = 8
        for i, row in enumerate(cleaned_rows):
            if len(row) != expected_columns:
                print(f"Debug: Row {i} has {len(row)} columns, expected {expected_columns}")
                row = row[:expected_columns] + ["N/A"] * (expected_columns - len(row))

        pdf_path = _generate_pdf_report(
            title='Smart Recommendations Report',
            columns=['Product ID', 'Product Name', 'Total Sales',
                     'Gross Sales (PKR)', 'Gross Margin %', 'ITR',
                     'Rank', 'Recommendation'],
            rows=cleaned_rows,
            col_widths=[20, 80, 25, 35, 30, 25, 20, 60]
        )

        cursor.close()
        return jsonify({"pdf_url": f"/dss/download_report/{os.path.basename(pdf_path)}"})

    except Exception as e:
        print(f"Debug: Error in smart recommendations report: {str(e)}")
        return jsonify({"error": str(e)}), 500



@dss_bp.route('/dss/report/profit-margin-unitwise', methods=['GET'])
def report_profit_margin_unitwise():
    try:
        conn = mysql.connection
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT p.product_id,
                   p.product_name,
                   COALESCE(p.dosage_form, 'Unit') AS unit_type,
                   COALESCE(p.cost_price, 0) AS unit_cost,
                   COALESCE(AVG(oi.unit_price), p.price, 0) AS unit_price,
                   COALESCE(SUM(oi.quantity), 0) AS qty_sold
            FROM products p
            LEFT JOIN order_items oi ON oi.product_id = p.product_id
            GROUP BY p.product_id, p.product_name, unit_type, unit_cost, p.price
            ORDER BY p.product_name ASC
            """
        )
        raw_rows = cursor.fetchall()
        cursor.close()

        # Build formatted rows with calculations
        rows = []
        for (product_id, product_name, unit_type, unit_cost, unit_price, qty_sold) in raw_rows:
            try:
                unit_cost_f = float(unit_cost or 0)
                unit_price_f = float(unit_price or 0)
                qty_sold_i = int(qty_sold or 0)
            except Exception:
                unit_cost_f = 0.0
                unit_price_f = 0.0
                qty_sold_i = 0

            unit_profit = max(0.0, unit_price_f - unit_cost_f) if unit_price_f >= 0 and unit_cost_f >= 0 else (unit_price_f - unit_cost_f)
            total_profit = unit_profit * qty_sold_i
            margin_pct = ((unit_price_f - unit_cost_f) / unit_price_f * 100.0) if unit_price_f > 0 else 0.0

            rows.append([
                product_id,
                product_name,
                unit_type,
                f"{unit_cost_f:.2f}",
                f"{unit_price_f:.2f}",
                f"{unit_profit:.2f}",
                qty_sold_i,
                f"{total_profit:.2f}",
                f"{margin_pct:.2f}%"
            ])

        pdf_path = _generate_pdf_report(
            title='Unit-wise Profit Margin Report',
            columns=['Product ID', 'Product Name', 'Unit Type', 'Unit Cost', 'Unit Price', 'Unit Profit', 'Units Sold', 'Total Profit', 'Margin %'],
            rows=rows,
            col_widths=[20, 90, 25, 25, 25, 25, 25, 30, 25]
        )

        return jsonify({"pdf_url": f"/dss/download_report/{os.path.basename(pdf_path)}"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Smart Recommendations
@dss_bp.route('/smart_recommendations', methods=['GET'])
def smart_recommendations():
    try:
        import numpy as np
        from sklearn.preprocessing import MinMaxScaler
        from datetime import datetime

        # fallback FAHP if custom not found
        try:
            from fahp_custom import fahp
        except ImportError:
            def fahp(matrix):
                n = len(matrix)
                fuzzy_sums = [np.zeros(3) for _ in range(n)]
                for i in range(n):
                    for j in range(n):
                        fuzzy_sums[i] += np.array(matrix[i][j])
                total_sum = np.sum(fuzzy_sums, axis=0)
                weights = []
                for i in range(n):
                    l = fuzzy_sums[i][0] / total_sum[2]
                    m = fuzzy_sums[i][1] / total_sum[1]
                    u = fuzzy_sums[i][2] / total_sum[0]
                    weights.append((l + m + u) / 3)
                weights = np.array(weights)
                return weights / np.sum(weights)

        conn = mysql.connection
        cursor = conn.cursor()

        # Get all products with comprehensive historical sales data
        cursor.execute("""
            SELECT 
                p.product_id, 
                p.product_name, 
                p.stock_quantity,
                p.cost_price,
                p.price,
                COALESCE(SUM(oi.quantity), 0) AS total_sales,
                COALESCE(SUM(oi.unit_price * oi.quantity), 0) AS gross_sales,
                COALESCE(SUM(oi.quantity * p.cost_price), 0) AS cogs,
                COUNT(DISTINCT o.order_id) AS total_orders,
                COUNT(DISTINCT DATE_FORMAT(o.order_date, '%Y-%m')) AS active_months,
                MIN(o.order_date) as first_sale_date,
                MAX(o.order_date) as last_sale_date
            FROM products p
            LEFT JOIN order_items oi ON p.product_id = oi.product_id
            LEFT JOIN orders o ON oi.order_id = o.order_id
            WHERE o.order_date >= '2024-01-01' OR o.order_date IS NULL
            GROUP BY p.product_id, p.product_name, p.stock_quantity, p.cost_price, p.price
            ORDER BY gross_sales DESC
        """)

        products = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        products = [dict(zip(columns, row)) for row in products]

        # FAHP fuzzy matrix
        fuzzy_matrix = [
            [[1, 1, 1], [1, 2, 3], [3, 4, 5], [2, 3, 4], [1, 2, 3], [2, 3, 4]],
            [[1/3, 1/2, 1], [1, 1, 1], [2, 3, 4], [1, 2, 3], [1, 2, 3], [1, 2, 3]],
            [[1/5, 1/4, 1/3], [1/4, 1/3, 1/2], [1, 1, 1], [1, 2, 3], [1, 2, 3], [1, 2, 3]],
            [[1/4, 1/3, 1/2], [1/3, 1/2, 1], [1/3, 1/2, 1], [1, 1, 1], [1, 2, 3], [1, 2, 3]],
            [[1/3, 1/2, 1], [1/3, 1/2, 1], [1/3, 1/2, 1], [1/3, 1/2, 1], [1, 1, 1], [1, 2, 3]],
            [[1/4, 1/3, 1/2], [1/3, 1/2, 1], [1/3, 1/2, 1], [1/3, 1/2, 1], [1/3, 1/2, 1], [1, 1, 1]]
        ]
        fahp_weights = fahp(fuzzy_matrix)

        decision_matrix = []
        result_data = []

        for p in products:
            cogs = float(p['cogs'] or 0)
            stock_qty = float(p['stock_quantity'] or 0)
            total_sales = float(p['total_sales'] or 0)
            total_orders = float(p['total_orders'] or 0)
            gross_sales = float(p['gross_sales'] or 0)
            cost_price = float(p['cost_price'] or 0)
            price = float(p['price'] or 0)

            # KPIs
            avg_inventory = max(0.001, stock_qty / 2)
            gross_margin = round(((gross_sales - cogs) / gross_sales) * 100, 2) if gross_sales > 0 else 0
            itr = round(cogs / avg_inventory, 2) if avg_inventory > 0 else 0

            decision_matrix.append([itr, gross_sales, gross_margin, total_sales, stock_qty, total_orders])

            # Calculate additional metrics from historical data
            active_months = int(p.get('active_months', 0))
            first_sale_date = p.get('first_sale_date')
            last_sale_date = p.get('last_sale_date')
            
            # Calculate sales velocity (sales per month)
            sales_velocity = round(total_sales / max(active_months, 1), 2)
            
            # Calculate days since last sale
            days_since_last_sale = 0
            if last_sale_date:
                days_since_last_sale = (datetime.now() - last_sale_date).days
            
            result_data.append({
                "product_id": p['product_id'],
                "product_name": p['product_name'],
                "total_sales": total_sales,
                "gross_sales": gross_sales,
                "cogs": cogs,
                "gross_margin": gross_margin,
                "inventory_turnover_rate": itr,
                "stock_quantity": stock_qty,
                "total_orders": total_orders,
                "active_months": active_months,
                "sales_velocity": sales_velocity,
                "days_since_last_sale": days_since_last_sale,
                "first_sale_date": first_sale_date.strftime("%Y-%m-%d") if first_sale_date else "N/A",
                "last_sale_date": last_sale_date.strftime("%Y-%m-%d") if last_sale_date else "N/A",
                "fahp_score": 0,
                "rank": 0,
                "recommendation": "",
                "reason": ""
            })

        # Normalize + score
        X = np.array(decision_matrix, dtype=float)
        scaler = MinMaxScaler()
        X_norm = scaler.fit_transform(X)

        impacts = ['+', '+', '+', '+', '-', '+']
        for i, impact in enumerate(impacts):
            if impact == '-':
                X_norm[:, i] = 1 - X_norm[:, i]

        scores = np.dot(X_norm, fahp_weights)
        ranks = np.argsort(-scores) + 1

        for i, product in enumerate(result_data):
            product["score"] = round(scores[i], 4)
            product["rank"] = int(ranks[i])
            product["fahp_score"] = round(scores[i], 4)

            if product["rank"] <= 3:
                product["recommendation"] = "Promote & Restock"
                product["reason"] = "High demand, high profit, and low stock issues."
            elif product["rank"] <= 6:
                product["recommendation"] = "Monitor Closely"
                product["reason"] = "Mixed KPI performance."
            else:
                product["recommendation"] = "Low Priority"
                product["reason"] = "Low demand because of margin issues."

        # UPSERT into DB
        upsert_query = """
            INSERT INTO smart_recommendations 
            (product_id, product_name, total_sales, gross_sales, cogs, gross_margin,
             inventory_turnover_rate, fahp_score, rank, recommendation, reason) 
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
            product_name = VALUES(product_name),
            total_sales = VALUES(total_sales),
            gross_sales = VALUES(gross_sales),
            cogs = VALUES(cogs),
            gross_margin = VALUES(gross_margin),
            inventory_turnover_rate = VALUES(inventory_turnover_rate),
            fahp_score = VALUES(fahp_score),
            rank = VALUES(rank),
            recommendation = VALUES(recommendation),
            reason = VALUES(reason)
        """
        for product in result_data:
            cursor.execute(upsert_query, (
                product["product_id"],
                product["product_name"],
                product["total_sales"],
                product["gross_sales"],
                product["cogs"],
                product["gross_margin"],
                product["inventory_turnover_rate"],
                product["fahp_score"],
                product["rank"],
                product["recommendation"],
                product["reason"]
            ))

        conn.commit()
        cursor.close()
        return jsonify(result_data)

    except Exception as e:
        return jsonify({"error": f"Error: {str(e)}"}), 500


# Seasonal Forecasting

@dss_bp.route('/seasonal_forecast', methods=['GET'])
def seasonal_forecast():
    try:
        conn = mysql.connection
        cursor = conn.cursor()

        # 1️⃣ Enhanced Data Requirements - Comprehensive Historical Sales Analysis
        query = """
            SELECT 
                p.product_id, 
                p.product_name, 
                o.order_date, 
                oi.quantity, 
                oi.unit_price,
                p.cost_price,
                p.stock_quantity,
                o.customer_id,
                o.total_amount,
                o.payment_method
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.order_id
            JOIN products p ON p.product_id = oi.product_id
            WHERE o.order_date >= '2023-01-01'  -- Increased historical data range
            ORDER BY o.order_date DESC
        """
        cursor.execute(query)
        rows = cursor.fetchall()
        column_names = [desc[0] for desc in cursor.description]
        sales_data = [dict(zip(column_names, row)) for row in rows]

        print(f"🔍 Seasonal Forecast: Processing {len(sales_data)} sales records")

        # 2️⃣ Advanced Data Aggregation & Seasonal Analysis
        monthly_sales = defaultdict(lambda: defaultdict(int))
        monthly_revenue = defaultdict(lambda: defaultdict(float))
        product_info = {}
        customer_patterns = defaultdict(lambda: defaultdict(int))
        
        print(f"🔍 Starting data aggregation and analysis...")

        for row in sales_data:
            if row['order_date'] is None:
                continue
                
            product_id = row['product_id']
            product_name = row['product_name']
            quantity = row['quantity']
            unit_price = float(row['unit_price'] or 0)
            cost_price = float(row['cost_price'] or 0)
            order_date = row['order_date']
            customer_id = row['customer_id']
            
            # Store comprehensive product information
            if product_id not in product_info:
                product_info[product_id] = {
                    'name': product_name,
                    'stock_quantity': row['stock_quantity'],
                    'cost_price': cost_price
                }

            month = order_date.strftime('%Y-%m')
            monthly_sales[product_id][month] += quantity
            monthly_revenue[product_id][month] += (quantity * unit_price)
            
            # Customer behavior analysis
            customer_patterns[product_id][customer_id] += quantity

        # 3️⃣ Advanced Forecasting Algorithms
        def exponential_smoothing(values, alpha=0.3):
            """Exponential smoothing for trend detection"""
            if len(values) < 1:  # Allow single data point
                return values
            smoothed = [values[0]]
            for i in range(1, len(values)):
                smoothed.append(alpha * values[i] + (1 - alpha) * smoothed[i-1])
            return np.array(smoothed)

        def detect_seasonality(sales_values, months):
            """Advanced seasonality detection using statistical methods"""
            sales_values_length = len(sales_values)
            if sales_values_length < 3:  # Reduced from 6 to 3
                return "Insufficient Data", 0.0
            
            # Calculate seasonal strength
            total_sales = float(sum(sales_values))
            if total_sales == 0:
                return "No Sales", 0.0
                
            # Seasonal variation coefficient
            mean_sales = float(np.mean(sales_values))
            seasonal_variance = float(np.var(sales_values))
            seasonal_coefficient = (seasonal_variance / (mean_sales ** 2)) if mean_sales > 0 else 0.0
            
            # Determine seasonality type
            seasonal_coefficient_float = float(seasonal_coefficient)
            if seasonal_coefficient_float > 0.5:
                return "Strong Seasonality", seasonal_coefficient_float
            elif seasonal_coefficient_float > 0.2:
                return "Moderate Seasonality", seasonal_coefficient_float
            else:
                return "Low Seasonality", seasonal_coefficient_float

        def calculate_peak_season(sales_by_month, sorted_months, avg_sales):
            """Calculate peak season months with better logic"""
            if avg_sales == 0:
                return []
                
            high_season_threshold = avg_sales * 1.2  # Reduced threshold
            
            high_season_months = []
            for month in sorted_months:
                if float(sales_by_month[month]) >= high_season_threshold:
                    high_season_months.append(month)
            
            return high_season_months

        def calculate_forecast_accuracy(actual, predicted):
            """Calculate MAPE and forecast accuracy"""
            if actual == 0:
                return 0.0, 0.0
            
            mape = abs(actual - predicted) / actual * 100
            accuracy = max(0, 100 - mape)
            return mape, accuracy

        def calculate_inventory_kpis(sales_values, stock_quantity, cost_price):
            """Calculate comprehensive inventory KPIs"""
            # Convert numpy array to list for safe operations
            if isinstance(sales_values, np.ndarray):
                sales_values = sales_values.tolist()
                
            total_quantity = float(sum(sales_values))
            sales_values_length = len(sales_values)
            avg_monthly_sales = total_quantity / sales_values_length if sales_values_length > 0 else 0.0
            
            # Inventory Turnover Rate
            cogs = total_quantity * cost_price
            avg_inventory = stock_quantity / 2.0 if stock_quantity else 1.0
            itr = cogs / avg_inventory if avg_inventory > 0 else 0.0
            
            # Days of Inventory on Hand
            days_on_hand = (avg_inventory / avg_monthly_sales * 30) if avg_monthly_sales > 0 else 365.0
            
            # Safety Stock Calculation
            safety_stock = avg_monthly_sales * 1.5  # 1.5 months buffer
            
            return {
                'itr': round(itr, 2),
                'days_on_hand': round(days_on_hand, 1),
                'safety_stock': round(safety_stock, 0),
                'avg_monthly_sales': round(avg_monthly_sales, 2)
            }

        forecast_results = []
        

        for product_id, sales_by_month in monthly_sales.items():
            try:
                sorted_months = sorted(sales_by_month.keys())
                sales_values = np.array([sales_by_month[m] for m in sorted_months], dtype=float)
                revenue_values = np.array([monthly_revenue[product_id][m] for m in sorted_months], dtype=float)
                
                sales_values_length = len(sales_values)
                if sales_values_length < 1:  # Reduced from 2 to 1
                    print(f"⚠️ Skipping product {product_id}: Only {sales_values_length} months of data")
                    continue
                    
                
                
                # Additional safety check for numpy arrays
                if not isinstance(sales_values, np.ndarray) or not isinstance(revenue_values, np.ndarray):
                    print(f"⚠️ Skipping product {product_id}: Invalid data types")
                    continue
                    
            except Exception as e:
                print(f"❌ Error processing product {product_id}: {str(e)}")
                continue

            # 4️⃣ Advanced Forecasting with Multiple Algorithms
            # Exponential Smoothing
            if sales_values_length >= 2:
                smoothed_values = exponential_smoothing(sales_values, alpha=0.3)
            else:
                smoothed_values = sales_values
                
            # Ensure we have valid numeric data - CONVERT TO FLOAT EXPLICITLY
            sales_sum = float(np.sum(sales_values))
            sales_values_list = sales_values.tolist() if isinstance(sales_values, np.ndarray) else sales_values
            
            if sales_values_length == 0 or sales_sum == 0:
                print(f"⚠️ Skipping product {product_id}: No valid sales data")
                continue
            
            # Trend Analysis
            trend_coefficient = 0
            trend_direction = "Stable"
            trend_strength = 0
            
            if sales_values_length >= 2:
                # Linear trend calculation
                x = np.arange(sales_values_length)
                trend_coefficient = np.polyfit(x, sales_values, 1)[0]
                trend_coefficient_float = float(trend_coefficient)
                trend_direction = "Strongly Increasing" if trend_coefficient_float > 2 else \
                                "Increasing" if trend_coefficient_float > 0 else \
                                "Strongly Decreasing" if trend_coefficient_float < -2 else \
                                "Decreasing" if trend_coefficient_float < 0 else "Stable"
                
                # Trend strength
                mean_sales_for_trend = float(np.mean(sales_values))
                trend_strength = abs(trend_coefficient_float) / mean_sales_for_trend if mean_sales_for_trend > 0 else 0

            # 5️⃣ Enhanced Seasonal Analysis
            seasonality_type, seasonal_strength = detect_seasonality(sales_values, sorted_months)
            
            # Identify peak seasons with improved logic
            avg_sales = float(np.mean(sales_values))
            high_season_months = calculate_peak_season(sales_by_month, sorted_months, avg_sales)
            
            if high_season_months:
                month_names = [calendar.month_name[int(m.split('-')[1])] for m in high_season_months]
                
                # Better season type formatting
                if len(month_names) > 1:
                    # Check if months are consecutive
                    month_nums = [int(m.split('-')[1]) for m in high_season_months]
                    if max(month_nums) - min(month_nums) == len(month_nums) - 1:
                        season_type = f"Peak Season ({month_names[0]}-{month_names[-1]})"
                    else:
                        season_type = f"Peak Months ({', '.join(month_names[:3])}{'...' if len(month_names) > 3 else ''})"
                else:
                    season_type = f"Peak Season ({month_names[0]})"
                
                peak_season_date = datetime.strptime(high_season_months[0], "%Y-%m").date()
                season_end = datetime.strptime(high_season_months[-1], "%Y-%m").date()
            else:
                season_type = seasonality_type if seasonality_type != "Insufficient Data" else "No Clear Pattern"
                peak_season_date = datetime.strptime(sorted_months[-1], "%Y-%m").date()
                season_end = peak_season_date

            # 6️⃣ Advanced Demand Prediction
            # Multiple prediction methods
            simple_avg = float(np.mean(sales_values))
            
            if sales_values_length >= 2:
                weighted_avg = float(np.average(sales_values, weights=np.arange(1, sales_values_length + 1)))
                trend_adjusted = simple_avg + trend_coefficient_float
            else:
                weighted_avg = simple_avg
                trend_adjusted = simple_avg
            
            # Select best prediction method based on data quality
            if sales_values_length >= 4:
                prediction = round(trend_adjusted)
                prediction_method = "Trend-Adjusted Average"
            elif sales_values_length >= 2:
                prediction = round(weighted_avg)
                prediction_method = "Weighted Average"
            else:
                prediction = round(simple_avg)
                prediction_method = "Simple Average"
            
            prediction = max(prediction, 1)  # Ensure minimum prediction

            # 7️⃣ Comprehensive KPI Calculations
            actual_demand = float(sales_values[-1]) if sales_values_length > 0 else 0
            mape, forecast_accuracy = calculate_forecast_accuracy(actual_demand, prediction) if actual_demand > 0 else (0, 0)
            
            # Inventory KPIs
            inventory_kpis = calculate_inventory_kpis(
                sales_values_list,
                product_info[product_id]['stock_quantity'],
                product_info[product_id]['cost_price']
            )
            
            # Customer Analysis
            unique_customers = len(customer_patterns[product_id])
            customer_values = list(customer_patterns[product_id].values())
            avg_customer_order = sum(customer_values) / unique_customers if unique_customers > 0 else 0
            
            # 8️⃣ Future Forecasts (Next 3 months)
            future_forecasts = []
            if sales_values_length > 0:
                current_month = datetime.strptime(sorted_months[-1], "%Y-%m")
                
                for i in range(1, 4):
                    future_month = current_month + timedelta(days=30*i)
                    future_month_str = future_month.strftime("%Y-%m")
                    
                    # Apply seasonal adjustment and trend
                    seasonal_factor = 1.0
                    if high_season_months:
                        # Check if future month is in high season
                        future_month_num = future_month.month
                        for high_season_month in high_season_months:
                            if int(high_season_month.split('-')[1]) == future_month_num:
                                seasonal_factor = 1.3
                                break
                    
                    future_prediction = round(prediction * seasonal_factor * (1 + trend_coefficient_float * 0.1))
                    future_forecasts.append({
                        "month": future_month_str,
                        "predicted_demand": future_prediction,
                        "seasonal_factor": seasonal_factor
                    })

            # 9️⃣ Enhanced Result with All KPIs
            result = {
                "product_id": product_id,
                "product_name": product_info[product_id]['name'],
                
                # Seasonal Analysis
                "season_type": season_type,
                "seasonal_strength": round(seasonal_strength, 3),
                "peak_season_date": peak_season_date.strftime("%Y-%m-%d"),
                "season_end_date": season_end.strftime("%Y-%m-%d"),
                
                # Demand Forecasting
                "predicted_demand": f"{prediction} units",
                "prediction_method": prediction_method,
                "actual_demand": f"{actual_demand} units",
                "future_forecasts": future_forecasts,
                
                # Forecast Accuracy
                "forecast_accuracy": f"{forecast_accuracy:.1f}%",
                "mape": f"{mape:.1f}%",
                "trend_direction": trend_direction,
                "trend_strength": round(trend_strength, 3),
                
                # Inventory KPIs
                "inventory_turnover_rate": f"{inventory_kpis['itr']} times/year",
                "days_of_inventory": f"{inventory_kpis['days_on_hand']} days",
                "safety_stock": f"{inventory_kpis['safety_stock']} units",
                "avg_monthly_sales": f"{inventory_kpis['avg_monthly_sales']} units",
                
                # Data Quality & Analysis
                "historical_months": sales_values_length,
                "data_quality": "High" if sales_values_length >= 6 else "Medium" if sales_values_length >= 3 else "Low",
                "unique_customers": unique_customers,
                "avg_customer_order": round(avg_customer_order, 1),
                "total_revenue": f"Rs. {sum(revenue_values.tolist()):.2f}" if isinstance(revenue_values, np.ndarray) else f"Rs. {sum(revenue_values):.2f}",
                "avg_unit_price": f"Rs. {float(np.mean(revenue_values/sales_values)):.2f}" if sales_values_length > 0 and sales_sum > 0 else "Rs. 0.00"
            }
            forecast_results.append(result)

            # 🔟 Enhanced Database Storage with UPSERT
            upsert_query = """
                INSERT INTO seasonal_forecasts 
                (product_id, year, season_type, predicted_demand, actual_demand, forecast_accuracy,
                inventory_turnover_rate, preparation_start_date, peak_season_date, season_end_date) 
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                season_type = VALUES(season_type),
                predicted_demand = VALUES(predicted_demand),
                actual_demand = VALUES(actual_demand),
                forecast_accuracy = VALUES(forecast_accuracy),
                inventory_turnover_rate = VALUES(inventory_turnover_rate),
                preparation_start_date = VALUES(preparation_start_date),
                peak_season_date = VALUES(peak_season_date),
                season_end_date = VALUES(season_end_date)
            """
            
            # Extract year from last month
            last_month = sorted_months[-1] if sorted_months else "2024-01"
            year = int(last_month.split('-')[0])
            preparation_start_date = datetime.strptime(sorted_months[0], "%Y-%m").date() if sorted_months else datetime.now().date()
            
            cursor.execute(upsert_query, (
                product_id,
                year,
                season_type,
                prediction,
                actual_demand,
                forecast_accuracy,
                inventory_kpis['itr'],
                preparation_start_date.strftime("%Y-%m-%d"),
                peak_season_date.strftime("%Y-%m-%d"),
                season_end.strftime("%Y-%m-%d")
            ))

        conn.commit()
        cursor.close()
        
        
        return jsonify(forecast_results)

    except Exception as e:
        print(f"❌ Seasonal Forecast Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


# Customer Purchase Patterns and KPI Analysis
@dss_bp.route('/api/customer_purchase_patterns', methods=['GET'])
def customer_purchase_patterns():
    try:
        conn = mysql.connection
        cursor = conn.cursor()

        # Get comprehensive historical order data
        query = """
        SELECT 
            o.customer_id,
            oi.product_id,
            p.product_name,
            oi.quantity,
            oi.unit_price,
            p.cost_price,
            o.order_date,
            o.payment_method,
            o.total_amount
        FROM order_items oi
        JOIN orders o ON oi.order_id = o.order_id
        JOIN products p ON oi.product_id = p.product_id
        WHERE o.order_date >= '2024-01-01'  -- Use all historical data
        ORDER BY o.order_date DESC
        """
        cursor.execute(query)
        rows = cursor.fetchall()

        data = {}
        for row in rows:
            customer_id, product_id, product_name, quantity, unit_price, cost_price, order_date, payment_method, total_amount = row
            if customer_id is None:
                continue
            if customer_id not in data:
                data[customer_id] = []
            data[customer_id].append({
                "product_id": product_id,
                "product_name": product_name,
                "quantity": quantity,
                "unit_price": float(unit_price),
                "cost_price": float(cost_price),
                "order_date": order_date,
                "payment_method": payment_method,
                "total_amount": float(total_amount) if total_amount else 0
            })

        results = []
        for customer_id, items in data.items():
            total_quantity = sum(d["quantity"] for d in items)
            total_unit_price_sum = sum(d["quantity"] * d["unit_price"] for d in items)
            total_cost_sum = sum(d["quantity"] * d["cost_price"] for d in items)

            # KPIs
            product_sales = total_unit_price_sum
            gross_margin = ((product_sales - total_cost_sum) / product_sales) * 100 if product_sales > 0 else 0
            inventory_turnover_rate = total_cost_sum / 30 if total_cost_sum > 0 else 0
            purchase_frequency = len(items)

            # NEXT PREDICTED PURCHASE DATE
            sorted_dates = sorted(d["order_date"] for d in items)
            if len(sorted_dates) >= 2:
                days_diff = (sorted_dates[-1] - sorted_dates[-2]).days
            else:
                days_diff = 30
            next_predicted_purchase_date = sorted_dates[-1] + timedelta(days=days_diff)

            # CONFIDENCE SCORE
            confidence_score = min(100, purchase_frequency * 10)

            # Normalization for FAHP Score
            normalized_frequency = min(purchase_frequency / 10.0, 1.0)  
            normalized_gross_margin = min(gross_margin / 100.0, 1.0)    
            normalized_turnover_rate = min(inventory_turnover_rate / 1000.0, 1.0)  
            fahp_score = (0.4 * normalized_frequency) + (0.3 * normalized_gross_margin) + (0.3 * normalized_turnover_rate)

            # Calculate additional historical insights
            payment_methods = list(set(d["payment_method"] for d in items))
            preferred_payment = max(payment_methods, key=payment_methods.count) if payment_methods else "N/A"
            
            # Calculate customer lifetime value
            customer_lifetime_value = sum(d["total_amount"] for d in items)
            
            # Calculate average order value
            avg_order_value = customer_lifetime_value / purchase_frequency if purchase_frequency > 0 else 0
            
            # Calculate days since last sale
            from datetime import datetime
            current_date = datetime.now()
            last_sale_date = sorted_dates[-1] if sorted_dates else current_date
            days_since_last_sale = (current_date - last_sale_date).days
            
            # Calculate customer loyalty score
            loyalty_score = min(100, purchase_frequency * 10 + (days_since_last_sale < 30) * 20)
            
            results.append({
                "customer_id": customer_id,
                "product_ids": ", ".join({str(d["product_id"]) for d in items}),
                "product_name": ", ".join({d["product_name"] for d in items}),
                "product_sales": f"{round(product_sales, 2)} PKR",
                "gross_margin": f"{round(gross_margin, 2)}%",
                "inventory_turnover_rate": f"{round(inventory_turnover_rate, 2)} times per period",
                "purchase_frequency": f"{purchase_frequency} times",
                "next_predicted_purchase_date": next_predicted_purchase_date.strftime("%Y-%m-%d"),
                "confidence_score": f"{confidence_score}/100",
                "fahp_score": f"{round(fahp_score, 4)} (FAHP Index)",
                "customer_lifetime_value": f"{round(customer_lifetime_value, 2)} PKR",
                "avg_order_value": f"{round(avg_order_value, 2)} PKR",
                "preferred_payment_method": preferred_payment,
                "loyalty_score": f"{loyalty_score}/100",
                "days_since_last_purchase": days_since_last_sale,
                "data_quality": "High" if purchase_frequency >= 5 else "Medium" if purchase_frequency >= 2 else "Low"
            })


            # Save Results to Database with UPSERT to prevent duplicates
            upsert_query = """
            INSERT INTO customer_purchase_patterns
            (customer_id, product_id, product_name, total_quantity_purchased, 
             product_sales, gross_margin, inventory_turnover_rate, 
             fahp_score, purchase_frequency, next_predicted_purchase_date, confidence_score) 
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
            product_name = VALUES(product_name),
            total_quantity_purchased = VALUES(total_quantity_purchased),
            product_sales = VALUES(product_sales),
            gross_margin = VALUES(gross_margin),
            inventory_turnover_rate = VALUES(inventory_turnover_rate),
            fahp_score = VALUES(fahp_score),
            purchase_frequency = VALUES(purchase_frequency),
            next_predicted_purchase_date = VALUES(next_predicted_purchase_date),
            confidence_score = VALUES(confidence_score)
            """
            cursor.execute(upsert_query, (
                customer_id,
                results[-1]["product_ids"],
                results[-1]["product_name"],
                total_quantity,
                product_sales,
                gross_margin,
                inventory_turnover_rate,
                fahp_score,
                purchase_frequency,
                results[-1]["next_predicted_purchase_date"],
                confidence_score
            ))

        conn.commit()
        cursor.close()
        return jsonify(results)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@dss_bp.route('/dss/medicine-sales-analysis', methods=['GET'])
def medicine_sales_analysis():
    """
    Comprehensive medicine sales analysis including per leaf and per box sales,
    profit margins, and brand performance
    """
    try:
        conn = mysql.connection
        cursor = conn.cursor()
        
        # Get comprehensive medicine sales data with packaging information
        query = """
            SELECT 
                p.product_id,
                p.product_name,
                p.brand,
                p.cost_price,
                p.price,
                COALESCE(p.dosage_form, 'Unit') AS packaging_type,
                SUM(oi.quantity) AS total_quantity_sold,
                SUM(oi.quantity * oi.unit_price) AS total_revenue,
                SUM(oi.quantity * p.cost_price) AS total_cost,
                COUNT(DISTINCT o.order_id) AS total_orders,
                MIN(o.order_date) AS first_sale_date,
                MAX(o.order_date) AS last_sale_date,
                AVG(oi.unit_price) AS avg_selling_price
            FROM products p
            LEFT JOIN order_items oi ON p.product_id = oi.product_id
            LEFT JOIN orders o ON oi.order_id = o.order_id
            WHERE p.category LIKE '%medicine%' OR p.category LIKE '%drug%' OR p.category LIKE '%tablet%' OR p.category LIKE '%syrup%' OR p.category LIKE '%cream%' OR p.category LIKE '%gel%'
            GROUP BY p.product_id, p.product_name, p.brand, p.cost_price, p.price, packaging_type
            HAVING total_quantity_sold > 0
            ORDER BY total_revenue DESC
        """
        
        cursor.execute(query)
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        
        if not rows:
            return jsonify({"error": "No medicine sales data found"}), 404
        
        results = []
        total_analysis = {
            "total_products": len(rows),
            "total_revenue": 0,
            "total_cost": 0,
            "total_profit": 0,
            "brands_analyzed": set(),
            "packaging_types": set()
        }
        
        for row in rows:
            data = dict(zip(columns, row))
            
            # Calculate per unit metrics
            unit_cost = float(data['cost_price'] or 0)
            unit_price = float(data['avg_selling_price'] or 0)
            
            # Calculate per leaf/box metrics (assuming standard packaging)
            if data['packaging_type'].lower() in ['tablet', 'capsule', 'leaf']:
                # For tablets/capsules, assume per leaf = per unit
                per_leaf_cost = unit_cost
                per_leaf_price = unit_price
                per_leaf_profit = per_leaf_price - per_leaf_cost
                per_leaf_margin = (per_leaf_profit / per_leaf_price * 100) if per_leaf_price > 0 else 0
                
                per_box_cost = unit_cost
                per_box_price = unit_price
                per_box_profit = per_box_price - per_box_cost
                per_box_margin = (per_box_profit / per_box_price * 100) if per_box_price > 0 else 0
                
            elif data['packaging_type'].lower() in ['syrup', 'liquid', 'ml']:
                # For liquids, assume per leaf = per unit
                per_leaf_cost = unit_cost
                per_leaf_price = unit_price
                per_leaf_profit = per_leaf_price - per_leaf_cost
                per_leaf_margin = (per_leaf_profit / per_leaf_price * 100) if per_leaf_price > 0 else 0
                
                per_box_cost = unit_cost
                per_box_price = unit_price
                per_box_profit = per_box_price - per_box_cost
                per_box_margin = (per_box_profit / per_box_price * 100) if per_box_price > 0 else 0
                
            else:  # Default for other types
                per_leaf_cost = unit_cost
                per_leaf_price = unit_price
                per_leaf_profit = per_leaf_price - per_leaf_cost
                per_leaf_margin = (per_leaf_profit / per_leaf_price * 100) if per_leaf_price > 0 else 0
                
                per_box_cost = unit_cost
                per_box_price = unit_price
                per_box_profit = per_box_price - per_box_cost
                per_box_margin = (per_box_profit / per_box_price * 100) if per_box_price > 0 else 0
            
            # Calculate total profit and margin
            total_profit = float(data['total_revenue'] or 0) - float(data['total_cost'] or 0)
            total_margin = (total_profit / float(data['total_revenue'] or 1) * 100) if float(data['total_revenue'] or 0) > 0 else 0
            
            # Calculate sales velocity
            if data['first_sale_date'] and data['last_sale_date']:
                first_date = data['first_sale_date']
                last_date = data['last_sale_date']
                days_active = (last_date - first_date).days
                sales_velocity = data['total_quantity_sold'] / max(days_active, 1) if days_active > 0 else 0
            else:
                sales_velocity = 0
            
            result_item = {
                "product_id": data['product_id'],
                "product_name": data['product_name'],
                "brand": data['brand'] or 'Generic',
                "packaging_type": data['packaging_type'],
                "total_quantity_sold": data['total_quantity_sold'],
                "total_revenue": round(float(data['total_revenue'] or 0), 2),
                "total_cost": round(float(data['total_cost'] or 0), 2),
                "total_profit": round(total_profit, 2),
                "total_margin": round(total_margin, 2),
                "per_leaf": {
                    "cost": round(per_leaf_cost, 2),
                    "price": round(per_leaf_price, 2),
                    "profit": round(per_leaf_profit, 2),
                    "margin": round(per_leaf_margin, 2)
                },
                "per_box": {
                    "cost": round(per_box_cost, 2),
                    "price": round(per_box_price, 2),
                    "profit": round(per_box_profit, 2),
                    "margin": round(per_box_margin, 2)
                },
                "sales_metrics": {
                    "total_orders": data['total_orders'],
                    "sales_velocity": round(sales_velocity, 2),
                    "first_sale_date": data['first_sale_date'].strftime("%Y-%m-%d") if data['first_sale_date'] else None,
                    "last_sale_date": data['last_sale_date'].strftime("%Y-%m-%d") if data['last_sale_date'] else None
                }
            }
            
            results.append(result_item)
            
            # Update totals
            total_analysis["total_revenue"] += float(data['total_revenue'] or 0)
            total_analysis["total_cost"] += float(data['total_cost'] or 0)
            total_analysis["total_profit"] += total_profit
            total_analysis["brands_analyzed"].add(data['brand'] or 'Generic')
            total_analysis["packaging_types"].add(data['packaging_type'])
        
        # Calculate overall metrics
        total_analysis["total_profit"] = round(total_analysis["total_profit"], 2)
        total_analysis["overall_margin"] = round((total_analysis["total_profit"] / total_analysis["total_revenue"] * 100) if total_analysis["total_revenue"] > 0 else 0, 2)
        total_analysis["brands_analyzed"] = list(total_analysis["brands_analyzed"])
        total_analysis["packaging_types"] = list(total_analysis["packaging_types"])
        
        cursor.close()
        
        return jsonify({
            "summary": total_analysis,
            "products": results
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@dss_bp.route('/dss/brand-performance-analysis', methods=['GET'])
def brand_performance_analysis():
    """
    Analyze brand performance including sales, profit margins, and market share
    """
    try:
        conn = mysql.connection
        cursor = conn.cursor()
        
        # Get brand-wise performance data
        query = """
            SELECT 
                COALESCE(p.brand, 'Generic') AS brand,
                COUNT(DISTINCT p.product_id) AS total_products,
                SUM(oi.quantity) AS total_quantity_sold,
                SUM(oi.quantity * oi.unit_price) AS total_revenue,
                SUM(oi.quantity * p.cost_price) AS total_cost,
                COUNT(DISTINCT o.order_id) AS total_orders,
                COUNT(DISTINCT o.customer_id) AS unique_customers,
                AVG(p.price) AS avg_product_price,
                AVG(p.cost_price) AS avg_product_cost
            FROM products p
            LEFT JOIN order_items oi ON p.product_id = oi.product_id
            LEFT JOIN orders o ON oi.order_id = o.order_id
            WHERE p.category LIKE '%medicine%' OR p.category LIKE '%drug%' OR p.category LIKE '%tablet%' OR p.category LIKE '%syrup%' OR p.category LIKE '%cream%' OR p.category LIKE '%gel%'
            GROUP BY p.brand
            HAVING total_quantity_sold > 0
            ORDER BY total_revenue DESC
        """
        
        cursor.execute(query)
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        
        if not rows:
            return jsonify({"error": "No brand performance data found"}), 404
        
        # Calculate total market metrics
        total_market_revenue = sum(float(row[columns.index('total_revenue')] or 0) for row in rows)
        total_market_quantity = sum(int(row[columns.index('total_quantity_sold')] or 0) for row in rows)
        
        results = []
        for row in rows:
            data = dict(zip(columns, row))
            
            total_revenue = float(data['total_revenue'] or 0)
            total_cost = float(data['total_cost'] or 0)
            total_profit = total_revenue - total_cost
            
            # Calculate metrics
            profit_margin = (total_profit / total_revenue * 100) if total_revenue > 0 else 0
            market_share_revenue = (total_revenue / total_market_revenue * 100) if total_market_revenue > 0 else 0
            market_share_quantity = (data['total_quantity_sold'] / total_market_quantity * 100) if total_market_quantity > 0 else 0
            avg_order_value = (total_revenue / data['total_orders']) if data['total_orders'] > 0 else 0
            customer_retention = (data['total_orders'] / data['unique_customers']) if data['unique_customers'] > 0 else 0
            
            # Calculate per unit metrics
            avg_unit_price = float(data['avg_product_price'] or 0)
            avg_unit_cost = float(data['avg_product_cost'] or 0)
            avg_unit_profit = avg_unit_price - avg_unit_cost
            avg_unit_margin = (avg_unit_profit / avg_unit_price * 100) if avg_unit_price > 0 else 0
            
            result_item = {
                "brand": data['brand'],
                "total_products": data['total_products'],
                "total_quantity_sold": data['total_quantity_sold'],
                "total_revenue": round(total_revenue, 2),
                "total_cost": round(total_cost, 2),
                "total_profit": round(total_profit, 2),
                "profit_margin": round(profit_margin, 2),
                "market_share": {
                    "by_revenue": round(market_share_revenue, 2),
                    "by_quantity": round(market_share_quantity, 2)
                },
                "sales_metrics": {
                    "total_orders": data['total_orders'],
                    "unique_customers": data['unique_customers'],
                    "avg_order_value": round(avg_order_value, 2),
                    "customer_retention": round(customer_retention, 2)
                },
                "unit_metrics": {
                    "avg_unit_price": round(avg_unit_price, 2),
                    "avg_unit_cost": round(avg_unit_cost, 2),
                    "avg_unit_profit": round(avg_unit_profit, 2),
                    "avg_unit_margin": round(avg_unit_margin, 2)
                }
            }
            
            results.append(result_item)
        
        # Sort by different criteria
        by_revenue = sorted(results, key=lambda x: x['total_revenue'], reverse=True)
        by_profit_margin = sorted(results, key=lambda x: x['profit_margin'], reverse=True)
        by_market_share = sorted(results, key=lambda x: x['market_share']['by_revenue'], reverse=True)
        
        cursor.close()
        
        return jsonify({
            "market_summary": {
                "total_brands": len(results),
                "total_market_revenue": round(total_market_revenue, 2),
                "total_market_quantity": total_market_quantity
            },
            "rankings": {
                "by_revenue": by_revenue,
                "by_profit_margin": by_profit_margin,
                "by_market_share": by_market_share
            },
            "all_brands": results
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500







@dss_bp.route('/dss/brand-sales-analysis', methods=['GET'])
def brand_sales_analysis():
    """
    Analyze sales performance by brand with detailed metrics
    """
    try:
        conn = mysql.connection
        cursor = conn.cursor()
        
        # Get brand-wise sales data from products table
        query = """
            SELECT 
                COALESCE(p.brand, 'Generic') AS brand,
                COUNT(DISTINCT p.product_id) AS total_products,
                SUM(oi.quantity) AS total_quantity_sold,
                SUM(oi.quantity * oi.unit_price) AS total_revenue,
                SUM(oi.quantity * p.cost_price) AS total_cost,
                COUNT(DISTINCT o.order_id) AS total_orders,
                COUNT(DISTINCT o.customer_id) AS unique_customers,
                AVG(p.price) AS avg_product_price,
                AVG(p.cost_price) AS avg_product_cost,
                MIN(o.order_date) AS first_sale_date,
                MAX(o.order_date) AS last_sale_date,
                AVG(oi.unit_price) AS avg_selling_price
            FROM products p
            LEFT JOIN order_items oi ON p.product_id = oi.product_id
            LEFT JOIN orders o ON oi.order_id = o.order_id
            GROUP BY p.brand
            HAVING total_quantity_sold > 0
            ORDER BY total_revenue DESC
        """
        
        cursor.execute(query)
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        
        if not rows:
            return jsonify({"error": "No brand sales data found"}), 404
        
        # Calculate total market metrics
        total_market_revenue = sum(float(row[columns.index('total_revenue')] or 0) for row in rows)
        total_market_quantity = sum(int(row[columns.index('total_quantity_sold')] or 0) for row in rows)
        total_market_cost = sum(float(row[columns.index('total_cost')] or 0) for row in rows)
        
        results = []
        for row in rows:
            data = dict(zip(columns, row))
            
            total_revenue = float(data['total_revenue'] or 0)
            total_cost = float(data['total_cost'] or 0)
            total_profit = total_revenue - total_cost
            
            # Calculate key metrics
            profit_margin = (total_profit / total_revenue * 100) if total_revenue > 0 else 0
            market_share_revenue = (total_revenue / total_market_revenue * 100) if total_market_revenue > 0 else 0
            market_share_quantity = (data['total_quantity_sold'] / total_market_quantity * 100) if total_market_quantity > 0 else 0
            
            # Calculate sales velocity
            if data['first_sale_date'] and data['last_sale_date']:
                first_date = data['first_sale_date']
                last_date = data['last_sale_date']
                days_active = (last_date - first_date).days
                sales_velocity = data['total_quantity_sold'] / max(days_active, 1) if days_active > 0 else 0
            else:
                sales_velocity = 0
            
            # Calculate per unit metrics
            avg_unit_price = float(data['avg_product_price'] or 0)
            avg_unit_cost = float(data['avg_product_cost'] or 0)
            avg_unit_profit = avg_unit_price - avg_unit_cost
            avg_unit_margin = (avg_unit_profit / avg_unit_price * 100) if avg_unit_price > 0 else 0
            
            # Calculate customer metrics
            avg_order_value = (total_revenue / data['total_orders']) if data['total_orders'] > 0 else 0
            customer_retention = (data['total_orders'] / data['unique_customers']) if data['unique_customers'] > 0 else 0
            
            # Calculate ROI
            roi = (total_profit / total_cost * 100) if total_cost > 0 else 0
            
            # Calculate inventory turnover
            inventory_turnover = (total_cost / 30) if total_cost > 0 else 0  # Assuming 30-day period
            
            result_item = {
                "brand": data['brand'],
                "product_metrics": {
                    "total_products": data['total_products'],
                    "avg_product_price": round(avg_unit_price, 2),
                    "avg_product_cost": round(avg_unit_cost, 2),
                    "avg_product_profit": round(avg_unit_profit, 2),
                    "avg_product_margin": round(avg_unit_margin, 2)
                },
                "sales_metrics": {
                    "total_quantity_sold": data['total_quantity_sold'],
                    "total_revenue": round(total_revenue, 2),
                    "total_cost": round(total_cost, 2),
                    "total_profit": round(total_profit, 2),
                    "profit_margin": round(profit_margin, 2),
                    "roi": round(roi, 2),
                    "sales_velocity": round(sales_velocity, 2),
                    "inventory_turnover": round(inventory_turnover, 2)
                },
                "market_metrics": {
                    "market_share_revenue": round(market_share_revenue, 2),
                    "market_share_quantity": round(market_share_quantity, 2),
                    "rank_by_revenue": 0,  # Will be calculated below
                    "rank_by_profit": 0,   # Will be calculated below
                    "rank_by_quantity": 0  # Will be calculated below
                },
                "customer_metrics": {
                    "total_orders": data['total_orders'],
                    "unique_customers": data['unique_customers'],
                    "avg_order_value": round(avg_order_value, 2),
                    "customer_retention": round(customer_retention, 2)
                },
                "timeline": {
                    "first_sale_date": data['first_sale_date'].strftime("%Y-%m-%d") if data['first_sale_date'] else None,
                    "last_sale_date": data['last_sale_date'].strftime("%Y-%m-%d") if data['last_sale_date'] else None
                }
            }
            
            results.append(result_item)
        
        # Calculate rankings
        for i, result in enumerate(results):
            # Revenue ranking
            revenue_rank = 1
            for other_result in results:
                if other_result['sales_metrics']['total_revenue'] > result['sales_metrics']['total_revenue']:
                    revenue_rank += 1
            result['market_metrics']['rank_by_revenue'] = revenue_rank
            
            # Profit ranking
            profit_rank = 1
            for other_result in results:
                if other_result['sales_metrics']['total_profit'] > result['sales_metrics']['total_profit']:
                    profit_rank += 1
            result['market_metrics']['rank_by_profit'] = profit_rank
            
            # Quantity ranking
            quantity_rank = 1
            for other_result in results:
                if other_result['sales_metrics']['total_quantity_sold'] > result['sales_metrics']['total_quantity_sold']:
                    quantity_rank += 1
            result['market_metrics']['rank_by_quantity'] = quantity_rank
        
        # Sort by different criteria
        by_revenue = sorted(results, key=lambda x: x['sales_metrics']['total_revenue'], reverse=True)
        by_profit = sorted(results, key=lambda x: x['sales_metrics']['total_profit'], reverse=True)
        by_profit_margin = sorted(results, key=lambda x: x['sales_metrics']['profit_margin'], reverse=True)
        by_quantity = sorted(results, key=lambda x: x['sales_metrics']['total_quantity_sold'], reverse=True)
        by_market_share = sorted(results, key=lambda x: x['market_metrics']['market_share_revenue'], reverse=True)
        
        # Calculate overall market summary
        total_market_profit = total_market_revenue - total_market_cost
        overall_market_margin = (total_market_profit / total_market_revenue * 100) if total_market_revenue > 0 else 0
        
        market_summary = {
            "total_brands": len(results),
            "total_market_revenue": round(total_market_revenue, 2),
            "total_market_cost": round(total_market_cost, 2),
            "total_market_profit": round(total_market_profit, 2),
            "overall_market_margin": round(overall_market_margin, 2),
            "total_market_quantity": total_market_quantity,
            "avg_profit_per_brand": round(total_market_profit / len(results), 2) if results else 0
        }
        
        cursor.close()
        
        return jsonify({
            "market_summary": market_summary,
            "rankings": {
                "by_revenue": by_revenue,
                "by_profit": by_profit,
                "by_profit_margin": by_profit_margin,
                "by_quantity": by_quantity,
                "by_market_share": by_market_share
            },
            "all_brands": results
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500