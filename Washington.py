# washington_real_estate.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class WashingtonRealEstateAnalyzer:
    def __init__(self, region_name):
        self.region = region_name
        self.colors = ['#2E8B57', '#4169E1', '#DC143C', '#FF8C00', '#6A5ACD', 
                      '#20B2AA', '#8B4513', '#228B22', '#FFD700', '#8A2BE2']
        
        self.start_year = 2002
        self.end_year = 2025
        
        # Configuration spécifique à chaque région de Washington
        self.config = self._get_region_config()
        
    def _get_region_config(self):
        """Retourne la configuration spécifique pour chaque région de Washington"""
        configs = {
            "Puget Sound": {
                "population_base": 4200000,
                "budget_base": 8500,
                "type": "tech_aerospace",
                "specialites": ["technologie", "aérospatial", "commerce", "logistique", "biotech"],
                "prix_m2_base": 6500,
                "segment_immobilier": "premium_tech",
                "currency": "USD",
                "major_cities": ["Seattle", "Bellevue", "Tacoma", "Redmond"]
            },
            "Seattle Metro": {
                "population_base": 2800000,
                "budget_base": 7200,
                "type": "urban_tech_commercial",
                "specialites": ["technologie", "commerce", "éducation", "santé", "culture"],
                "prix_m2_base": 7500,
                "segment_immobilier": "urban_premium",
                "currency": "USD",
                "major_cities": ["Seattle", "Bellevue", "Kirkland", "Shoreline"]
            },
            "Spokane Area": {
                "population_base": 580000,
                "budget_base": 1800,
                "type": "healthcare_education",
                "specialites": ["santé", "éducation", "manufacturing", "distribution", "services"],
                "prix_m2_base": 2800,
                "segment_immobilier": "affordable_urban",
                "currency": "USD",
                "major_cities": ["Spokane", "Spokane Valley", "Liberty Lake"]
            },
            "Olympic Peninsula": {
                "population_base": 320000,
                "budget_base": 1200,
                "type": "coastal_timber",
                "specialites": ["tourisme", "foresterie", "pêche", "conservation", "artisanat"],
                "prix_m2_base": 3200,
                "segment_immobilier": "rural_recreational",
                "currency": "USD",
                "major_cities": ["Port Angeles", "Sequim", "Bremerton"]
            },
            "Tri-Cities": {
                "population_base": 300000,
                "budget_base": 1500,
                "type": "energy_agricultural",
                "specialites": ["énergie", "agriculture", "recherche", "viniculture", "sciences"],
                "prix_m2_base": 2500,
                "segment_immobilier": "affordable_growth",
                "currency": "USD",
                "major_cities": ["Kennewick", "Pasco", "Richland"]
            },
            "Yakima Valley": {
                "population_base": 250000,
                "budget_base": 1100,
                "type": "agricultural_viticultural",
                "specialites": ["agriculture", "viniculture", "fruits", "hop", "tourisme_rural"],
                "prix_m2_base": 2200,
                "segment_immobilier": "rural_affordable",
                "currency": "USD",
                "major_cities": ["Yakima", "Ellensburg", "Wenatchee"]
            },
            "Vancouver Area": {
                "population_base": 500000,
                "budget_base": 2000,
                "type": "suburban_commercial",
                "specialites": ["commerce", "logistique", "services", "manufacturing", "résidentiel"],
                "prix_m2_base": 3800,
                "segment_immobilier": "suburban_growth",
                "currency": "USD",
                "major_cities": ["Vancouver", "Camas", "Battle Ground"]
            },
            # Configuration par défaut
            "default": {
                "population_base": 500000,
                "budget_base": 1500,
                "type": "mixed_development",
                "specialites": ["residentiel", "commerce_local", "services"],
                "prix_m2_base": 3500,
                "segment_immobilier": "mixed",
                "currency": "USD",
                "major_cities": ["Multiple cities"]
            }
        }
        
        return configs.get(self.region, configs["default"])
    
    def generate_financial_data(self):
        """Génère des données financières et immobilières pour la région de Washington"""
        print(f"🌲 Génération des données financières et immobilières pour {self.region}, Washington...")
        
        # Créer une base de données annuelle
        dates = pd.date_range(start=f'{self.start_year}-01-01', 
                             end=f'{self.end_year}-12-31', freq='Y')
        
        data = {'Year': [date.year for date in dates]}
        
        # Données démographiques
        data['Population'] = self._simulate_population(dates)
        data['Households'] = self._simulate_households(dates)
        data['Median_Income'] = self._simulate_median_income(dates)
        
        # Recettes régionales (en millions de dollars)
        data['Total_Revenue'] = self._simulate_total_revenue(dates)
        data['Property_Tax_Revenue'] = self._simulate_property_tax_revenue(dates)
        data['State_Federal_Funding'] = self._simulate_government_funding(dates)
        data['Business_Tax_Revenue'] = self._simulate_business_tax_revenue(dates)
        data['Other_Revenue'] = self._simulate_other_revenue(dates)
        
        # Dépenses régionales
        data['Total_Expenses'] = self._simulate_total_expenses(dates)
        data['Infrastructure_Expenses'] = self._simulate_infrastructure_expenses(dates)
        data['Public_Services_Expenses'] = self._simulate_public_services_expenses(dates)
        data['Education_Expenses'] = self._simulate_education_expenses(dates)
        data['Healthcare_Expenses'] = self._simulate_healthcare_expenses(dates)
        
        # Indicateurs financiers
        data['Budget_Surplus_Deficit'] = self._simulate_budget_balance(dates)
        data['Regional_Debt'] = self._simulate_regional_debt(dates)
        data['Debt_to_Revenue_Ratio'] = self._simulate_debt_ratio(dates)
        
        # Données immobilières (spécifiques à Washington)
        data['Median_Home_Price'] = self._simulate_median_home_price(dates)
        data['Price_per_Sqft'] = self._simulate_price_per_sqft(dates)
        data['Home_Sales_Volume'] = self._simulate_home_sales(dates)
        data['New_Construction_Permits'] = self._simulate_construction_permits(dates)
        data['Rental_Vacancy_Rate'] = self._simulate_vacancy_rate(dates)
        data['Average_Rent'] = self._simulate_average_rent(dates)
        
        # Investissements spécifiques adaptés à Washington
        data['Tech_Investment'] = self._simulate_tech_investment(dates)
        data['Infrastructure_Investment'] = self._simulate_infrastructure_investment(dates)
        data['Housing_Development_Investment'] = self._simulate_housing_investment(dates)
        data['Green_Energy_Investment'] = self._simulate_green_energy_investment(dates)
        data['Aerospace_Investment'] = self._simulate_aerospace_investment(dates)
        data['Agricultural_Investment'] = self._simulate_agricultural_investment(dates)
        
        df = pd.DataFrame(data)
        
        # Ajouter des tendances spécifiques au marché de Washington
        self._add_washington_trends(df)
        
        return df
    
    def _simulate_population(self, dates):
        """Simule la population de la région"""
        base_population = self.config["population_base"]
        
        population = []
        for i, date in enumerate(dates):
            # Croissance démographique de Washington (forte croissance)
            if self.config["type"] == "tech_aerospace":
                growth_rate = 0.018  # Très forte croissance dans Puget Sound
            elif self.config["type"] == "urban_tech_commercial":
                growth_rate = 0.016  # Forte croissance à Seattle
            elif self.config["type"] == "healthcare_education":
                growth_rate = 0.012  # Croissance modérée à Spokane
            else:
                growth_rate = 0.010  # Croissance modérée ailleurs
                
            growth = 1 + growth_rate * i
            population.append(base_population * growth)
        
        return population
    
    def _simulate_households(self, dates):
        """Simule le nombre de ménages"""
        base_households = self.config["population_base"] / 2.3  # Taille moyenne des ménages à Washington
        
        households = []
        for i, date in enumerate(dates):
            growth = 1 + 0.011 * i
            households.append(base_households * growth)
        
        return households
    
    def _simulate_median_income(self, dates):
        """Simule le revenu médian"""
        # Revenu médian de base selon la région
        if self.config["type"] == "tech_aerospace":
            base_income = 95000
        elif self.config["type"] == "urban_tech_commercial":
            base_income = 105000
        elif self.config["type"] == "healthcare_education":
            base_income = 65000
        else:
            base_income = 55000
        
        incomes = []
        for i, date in enumerate(dates):
            year = date.year
            # Croissance du revenu avec des variations
            if 2002 <= year <= 2007:
                growth = 1 + 0.035 * (year - 2002)
            elif 2008 <= year <= 2010:
                growth = 1 - 0.025 * (year - 2008)  # Baisse pendant la crise
            elif 2011 <= year <= 2019:
                growth = 1 + 0.040 * (year - 2011)  # Forte croissance tech
            elif 2020 <= year <= 2021:
                growth = 1 - 0.015  # Impact COVID modéré
            else:
                growth = 1 + 0.038 * (year - 2022)
            
            noise = np.random.normal(1, 0.04)
            incomes.append(base_income * growth * noise)
        
        return incomes
    
    def _simulate_total_revenue(self, dates):
        """Simule les recettes totales de la région"""
        base_revenue = self.config["budget_base"]
        
        revenue = []
        for i, date in enumerate(dates):
            # Croissance économique de Washington
            if self.config["type"] == "tech_aerospace":
                growth_rate = 0.052  # Croissance très forte dans la tech
            elif self.config["type"] == "urban_tech_commercial":
                growth_rate = 0.048  # Croissance forte à Seattle
            else:
                growth_rate = 0.038  # Croissance moyenne
                
            growth = 1 + growth_rate * i
            noise = np.random.normal(1, 0.07)
            revenue.append(base_revenue * growth * noise)
        
        return revenue
    
    def _simulate_property_tax_revenue(self, dates):
        """Simule les recettes de taxe foncière"""
        base_tax = self.config["budget_base"] * 0.30
        
        tax_revenue = []
        for i, date in enumerate(dates):
            growth = 1 + 0.025 * i
            noise = np.random.normal(1, 0.05)
            tax_revenue.append(base_tax * growth * noise)
        
        return tax_revenue
    
    def _simulate_government_funding(self, dates):
        """Simule le financement étatique et fédéral"""
        base_funding = self.config["budget_base"] * 0.28
        
        funding = []
        for i, date in enumerate(dates):
            year = date.year
            if year >= 2010:
                increase = 1 + 0.018 * (year - 2010)
            else:
                increase = 1
            
            noise = np.random.normal(1, 0.06)
            funding.append(base_funding * increase * noise)
        
        return funding
    
    def _simulate_business_tax_revenue(self, dates):
        """Simule les recettes fiscales des entreprises"""
        base_business_tax = self.config["budget_base"] * 0.25
        
        business_tax = []
        for i, date in enumerate(dates):
            multiplier = 1.6 if "technologie" in self.config["specialites"] else 1.0
            
            growth = 1 + 0.042 * i
            noise = np.random.normal(1, 0.10)
            business_tax.append(base_business_tax * growth * multiplier * noise)
        
        return business_tax
    
    def _simulate_other_revenue(self, dates):
        """Simule les autres recettes"""
        base_other = self.config["budget_base"] * 0.17
        
        other_revenue = []
        for i, date in enumerate(dates):
            growth = 1 + 0.032 * i
            noise = np.random.normal(1, 0.08)
            other_revenue.append(base_other * growth * noise)
        
        return other_revenue
    
    def _simulate_total_expenses(self, dates):
        """Simule les dépenses totales"""
        base_expenses = self.config["budget_base"] * 0.90
        
        expenses = []
        for i, date in enumerate(dates):
            growth = 1 + 0.040 * i
            noise = np.random.normal(1, 0.06)
            expenses.append(base_expenses * growth * noise)
        
        return expenses
    
    def _simulate_infrastructure_expenses(self, dates):
        """Simule les dépenses d'infrastructure"""
        base_infra = self.config["budget_base"] * 0.22
        
        infra_expenses = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2005, 2013, 2019, 2024]:
                multiplier = 1.5
            else:
                multiplier = 1.0
            
            growth = 1 + 0.035 * i
            noise = np.random.normal(1, 0.12)
            infra_expenses.append(base_infra * growth * multiplier * noise)
        
        return infra_expenses
    
    def _simulate_public_services_expenses(self, dates):
        """Simule les dépenses de services publics"""
        base_services = self.config["budget_base"] * 0.28
        
        services = []
        for i, date in enumerate(dates):
            growth = 1 + 0.034 * i
            noise = np.random.normal(1, 0.04)
            services.append(base_services * growth * noise)
        
        return services
    
    def _simulate_education_expenses(self, dates):
        """Simule les dépenses éducatives"""
        base_education = self.config["budget_base"] * 0.25
        
        education = []
        for i, date in enumerate(dates):
            growth = 1 + 0.038 * i
            noise = np.random.normal(1, 0.05)
            education.append(base_education * growth * noise)
        
        return education
    
    def _simulate_healthcare_expenses(self, dates):
        """Simule les dépenses de santé"""
        base_healthcare = self.config["budget_base"] * 0.15
        
        healthcare = []
        for i, date in enumerate(dates):
            growth = 1 + 0.042 * i
            noise = np.random.normal(1, 0.06)
            healthcare.append(base_healthcare * growth * noise)
        
        return healthcare
    
    def _simulate_budget_balance(self, dates):
        """Simule le surplus/déficit budgétaire"""
        balance = []
        for i, date in enumerate(dates):
            base_balance = self.config["budget_base"] * 0.10
            
            year = date.year
            if year >= 2014:
                improvement = 1 + 0.025 * (year - 2014)
            else:
                improvement = 1
            
            noise = np.random.normal(1, 0.18)
            balance.append(base_balance * improvement * noise)
        
        return balance
    
    def _simulate_regional_debt(self, dates):
        """Simule la dette régionale"""
        base_debt = self.config["budget_base"] * 0.60
        
        debt = []
        for i, date in enumerate(dates):
            year = date.year
            if year >= 2012:
                reduction = 1 - 0.018 * (year - 2012)
            else:
                reduction = 1.0
            
            noise = np.random.normal(1, 0.08)
            debt.append(base_debt * reduction * noise)
        
        return debt
    
    def _simulate_debt_ratio(self, dates):
        """Simule le ratio d'endettement"""
        ratios = []
        for i, date in enumerate(dates):
            base_ratio = 0.55
            
            year = date.year
            if year >= 2012:
                improvement = 1 - 0.020 * (year - 2012)
            else:
                improvement = 1
            
            noise = np.random.normal(1, 0.07)
            ratios.append(base_ratio * improvement * noise)
        
        return ratios
    
    def _simulate_median_home_price(self, dates):
        """Simule le prix médian des maisons (spécifique à Washington)"""
        base_price = self.config["prix_m2_base"] * 150  # Pour une maison moyenne de 150m²
        
        prices = []
        for i, date in enumerate(dates):
            year = date.year
            
            # Croissance du marché immobilier de Washington
            if self.config["segment_immobilier"] == "premium_tech":
                growth_rate = 0.058  # Croissance très forte dans la tech
            elif self.config["segment_immobilier"] == "urban_premium":
                growth_rate = 0.062  # Croissance très forte à Seattle
            elif self.config["segment_immobilier"] == "affordable_urban":
                growth_rate = 0.042  # Croissance modérée
            else:
                growth_rate = 0.038  # Croissance modérée
            
            # Ajustements annuels basés sur des événements réels
            if 2002 <= year <= 2006:
                multiplier = 1 + 0.10 * (year - 2002)
            elif 2007 <= year <= 2009:
                multiplier = 0.75  # Baisse modérée (moins sévère qu'en Californie)
            elif 2010 <= year <= 2019:
                multiplier = 1 + 0.12 * (year - 2010)  # Forte croissance tech
            elif 2020 <= year <= 2021:
                if "tech" in self.config["segment_immobilier"]:
                    multiplier = 1.08  # Résilience dans les zones tech
                else:
                    multiplier = 0.98
            else:
                multiplier = 1 + 0.07 * (year - 2022)
            
            growth = 1 + growth_rate * i
            noise = np.random.normal(1, 0.12)
            prices.append(base_price * growth * multiplier * noise)
        
        return prices
    
    def _simulate_price_per_sqft(self, dates):
        """Simule le prix au pied carré"""
        base_price_sqft = self.config["prix_m2_base"] / 10.764
        
        prices = []
        for i, date in enumerate(dates):
            median_price = self._simulate_median_home_price([date])[0]
            avg_home_size = 150 * 10.764
            prices.append(median_price / avg_home_size)
        
        return prices
    
    def _simulate_home_sales(self, dates):
        """Simule le volume des ventes immobilières"""
        base_sales = self.config["population_base"] / 110
        
        sales = []
        for i, date in enumerate(dates):
            year = date.year
            
            if 2002 <= year <= 2005:
                multiplier = 1 + 0.08 * (year - 2002)
            elif 2006 <= year <= 2009:
                multiplier = 0.65
            elif 2010 <= year <= 2019:
                multiplier = 1 + 0.09 * (year - 2010)
            elif 2020 <= year <= 2021:
                multiplier = 0.85
            else:
                multiplier = 1 + 0.07 * (year - 2022)
            
            growth = 1 + 0.014 * i
            noise = np.random.normal(1, 0.16)
            sales.append(base_sales * growth * multiplier * noise)
        
        return sales
    
    def _simulate_construction_permits(self, dates):
        """Simule les permis de construction"""
        base_permits = self.config["population_base"] / 550
        
        permits = []
        for i, date in enumerate(dates):
            year = date.year
            
            if year in [2005, 2014, 2019, 2023]:
                multiplier = 1.7
            elif year in [2008, 2011, 2020]:
                multiplier = 0.6
            else:
                multiplier = 1.0
            
            growth = 1 + 0.020 * i
            noise = np.random.normal(1, 0.22)
            permits.append(base_permits * growth * multiplier * noise)
        
        return permits
    
    def _simulate_vacancy_rate(self, dates):
        """Simule le taux d'inoccupation locative"""
        base_vacancy = 3.5
        
        vacancies = []
        for i, date in enumerate(dates):
            year = date.year
            
            if 2002 <= year <= 2006:
                rate = base_vacancy - 0.4 * (year - 2002)
            elif 2007 <= year <= 2010:
                rate = base_vacancy + 1.8
            elif 2011 <= year <= 2019:
                rate = base_vacancy - 0.25 * (year - 2011)
            elif 2020 <= year <= 2021:
                rate = base_vacancy + 1.2
            else:
                rate = base_vacancy - 0.15 * (year - 2022)
            
            noise = np.random.normal(0, 0.25)
            vacancies.append(max(1.0, rate + noise))
        
        return vacancies
    
    def _simulate_average_rent(self, dates):
        """Simule le loyer moyen"""
        base_rent = self.config["prix_m2_base"] / 32
        
        rents = []
        for i, date in enumerate(dates):
            year = date.year
            
            if 2002 <= year <= 2007:
                growth = 1 + 0.045 * (year - 2002)
            elif 2008 <= year <= 2010:
                growth = 1 - 0.015 * (year - 2008)
            elif 2011 <= year <= 2019:
                growth = 1 + 0.042 * (year - 2011)
            elif 2020 <= year <= 2021:
                growth = 1 - 0.005
            else:
                growth = 1 + 0.046 * (year - 2022)
            
            noise = np.random.normal(1, 0.07)
            rents.append(base_rent * growth * noise)
        
        return rents
    
    def _simulate_tech_investment(self, dates):
        """Simule l'investissement technologique"""
        base_investment = self.config["budget_base"] * 0.15
        
        multiplier = 2.8 if "technologie" in self.config["specialites"] else 0.6
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2000, 2007, 2012, 2017, 2021]:
                year_multiplier = 1.9
            else:
                year_multiplier = 1.0
            
            growth = 1 + 0.068 * i
            noise = np.random.normal(1, 0.18)
            investment.append(base_investment * growth * year_multiplier * multiplier * noise)
        
        return investment
    
    def _simulate_infrastructure_investment(self, dates):
        """Simule l'investissement en infrastructure"""
        base_investment = self.config["budget_base"] * 0.18
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2005, 2011, 2016, 2022]:
                year_multiplier = 1.8
            else:
                year_multiplier = 1.0
            
            growth = 1 + 0.042 * i
            noise = np.random.normal(1, 0.16)
            investment.append(base_investment * growth * year_multiplier * noise)
        
        return investment
    
    def _simulate_housing_investment(self, dates):
        """Simule l'investissement dans le logement"""
        base_investment = self.config["budget_base"] * 0.12
        
        multiplier = 1.4 if "residentiel" in self.config["specialites"] else 1.0
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2009, 2015, 2021]:
                year_multiplier = 1.7
            else:
                year_multiplier = 1.0
            
            growth = 1 + 0.045 * i
            noise = np.random.normal(1, 0.20)
            investment.append(base_investment * growth * year_multiplier * multiplier * noise)
        
        return investment
    
    def _simulate_green_energy_investment(self, dates):
        """Simule l'investissement dans les énergies vertes"""
        base_investment = self.config["budget_base"] * 0.10
        
        multiplier = 1.6  # Washington est leader en hydroélectricité
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            if year >= 2008:
                acceleration = 1 + 0.065 * (year - 2008)
            else:
                acceleration = 1.0
            
            growth = 1 + 0.052 * i
            noise = np.random.normal(1, 0.22)
            investment.append(base_investment * growth * acceleration * multiplier * noise)
        
        return investment
    
    def _simulate_aerospace_investment(self, dates):
        """Simule l'investissement aérospatial (spécifique à Washington)"""
        base_investment = self.config["budget_base"] * 0.08
        
        multiplier = 2.2 if "aérospatial" in self.config["specialites"] else 0.5
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2005, 2011, 2018, 2023]:
                year_multiplier = 1.7
            else:
                year_multiplier = 1.0
            
            growth = 1 + 0.035 * i
            noise = np.random.normal(1, 0.24)
            investment.append(base_investment * growth * year_multiplier * multiplier * noise)
        
        return investment
    
    def _simulate_agricultural_investment(self, dates):
        """Simule l'investissement agricole"""
        base_investment = self.config["budget_base"] * 0.07
        
        multiplier = 1.9 if "agriculture" in self.config["specialites"] else 0.7
        
        investment = []
        for i, date in enumerate(dates):
            year = date.year
            if year in [2010, 2014, 2019]:
                year_multiplier = 1.6
            else:
                year_multiplier = 1.0
            
            growth = 1 + 0.032 * i
            noise = np.random.normal(1, 0.19)
            investment.append(base_investment * growth * year_multiplier * multiplier * noise)
        
        return investment
    
    def _add_washington_trends(self, df):
        """Ajoute des tendances réalistes adaptées au marché de Washington"""
        for i, row in df.iterrows():
            year = row['Year']
            
            # Crise économique (2007-2009) - impact modéré
            if 2007 <= year <= 2009:
                df.loc[i, 'Median_Home_Price'] *= 0.75
                df.loc[i, 'Home_Sales_Volume'] *= 0.65
                df.loc[i, 'Aerospace_Investment'] *= 0.70
            
            # Boom tech (2012-2020) - très fort à Seattle
            if 2012 <= year <= 2020 and "technologie" in self.config["specialites"]:
                df.loc[i, 'Median_Home_Price'] *= 1.12
                df.loc[i, 'Tech_Investment'] *= 2.0
                df.loc[i, 'Median_Income'] *= 1.08
            
            # Expansion Amazon/Microsoft (2015-présent)
            if year >= 2015 and "technologie" in self.config["specialites"]:
                df.loc[i, 'Population'] *= 1.02
                df.loc[i, 'Business_Tax_Revenue'] *= 1.15
            
            # Développement des énergies vertes (à partir de 2008)
            if year >= 2008:
                df.loc[i, 'Green_Energy_Investment'] *= 1.3
            
            # Impact COVID-19 (2020-2021)
            if 2020 <= year <= 2021:
                if year == 2020:
                    df.loc[i, 'Home_Sales_Volume'] *= 0.80
                    df.loc[i, 'Aerospace_Investment'] *= 0.75
                else:
                    if "technologie" in self.config["specialites"]:
                        df.loc[i, 'Median_Home_Price'] *= 1.06
                    else:
                        df.loc[i, 'Median_Home_Price'] *= 1.01
            
            # Politiques de logement (à partir de 2016)
            if year >= 2016:
                df.loc[i, 'Housing_Development_Investment'] *= 1.25
                df.loc[i, 'New_Construction_Permits'] *= 1.15
            
            # Investissements infrastructure (2020-2025)
            if year >= 2020:
                df.loc[i, 'Infrastructure_Investment'] *= 1.35
                df.loc[i, 'Infrastructure_Expenses'] *= 1.25
    
    def create_financial_analysis(self, df):
        """Crée une analyse complète des finances et de l'immobilier de Washington"""
        plt.style.use('seaborn-v0_8')
        fig = plt.figure(figsize=(20, 28))
        
        # 1. Évolution des prix immobiliers
        ax1 = plt.subplot(5, 2, 1)
        self._plot_real_estate_prices(df, ax1)
        
        # 2. Activité immobilière
        ax2 = plt.subplot(5, 2, 2)
        self._plot_real_estate_activity(df, ax2)
        
        # 3. Évolution des recettes et dépenses
        ax3 = plt.subplot(5, 2, 3)
        self._plot_revenue_expenses(df, ax3)
        
        # 4. Structure des recettes
        ax4 = plt.subplot(5, 2, 4)
        self._plot_revenue_structure(df, ax4)
        
        # 5. Marché locatif
        ax5 = plt.subplot(5, 2, 5)
        self._plot_rental_market(df, ax5)
        
        # 6. Investissements régionaux
        ax6 = plt.subplot(5, 2, 6)
        self._plot_regional_investments(df, ax6)
        
        # 7. Démographie et revenus
        ax7 = plt.subplot(5, 2, 7)
        self._plot_demography_income(df, ax7)
        
        # 8. Dette et équilibre budgétaire
        ax8 = plt.subplot(5, 2, 8)
        self._plot_debt_budget(df, ax8)
        
        # 9. Construction et développement
        ax9 = plt.subplot(5, 2, 9)
        self._plot_construction_development(df, ax9)
        
        # 10. Investissements sectoriels
        ax10 = plt.subplot(5, 2, 10)
        self._plot_sectorial_investments(df, ax10)
        
        plt.suptitle(f'Financial and Real Estate Analysis of {self.region}, Washington ({self.start_year}-{self.end_year})', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.region.replace(" ", "_").lower()}_washington_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Générer les insights
        self._generate_washington_insights(df)
    
    def _plot_real_estate_prices(self, df, ax):
        """Plot de l'évolution des prix immobiliers"""
        ax.plot(df['Year'], df['Median_Home_Price']/1000, label='Median Home Price', 
               linewidth=3, color='#2E8B57', alpha=0.8)
        
        ax.set_title('Median Home Price Evolution (Thousand $)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Price (Thousand $)')
        ax.grid(True, alpha=0.3)
        
        # Ajouter des annotations pour les événements marquants
        ax.annotate('Economic Crisis', xy=(2008, df.loc[df['Year'] == 2008, 'Median_Home_Price'].values[0]/1000), 
                   xytext=(2008, df.loc[df['Year'] == 2008, 'Median_Home_Price'].values[0]/1000 * 0.7),
                   arrowprops=dict(arrowstyle='->', color='red'))
        
        ax.annotate('Tech Boom', xy=(2015, df.loc[df['Year'] == 2015, 'Median_Home_Price'].values[0]/1000), 
                   xytext=(2015, df.loc[df['Year'] == 2015, 'Median_Home_Price'].values[0]/1000 * 1.3),
                   arrowprops=dict(arrowstyle='->', color='green'))
    
    def _plot_real_estate_activity(self, df, ax):
        """Plot de l'activité immobilière"""
        ax.bar(df['Year'], df['Home_Sales_Volume'], label='Home Sales', 
              color='#4169E1', alpha=0.7)
        
        ax.set_title('Real Estate Market Activity', fontsize=12, fontweight='bold')
        ax.set_ylabel('Home Sales Volume', color='#4169E1')
        ax.tick_params(axis='y', labelcolor='#4169E1')
        ax.grid(True, alpha=0.3, axis='y')
        
        ax2 = ax.twinx()
        ax2.plot(df['Year'], df['Price_per_Sqft'], label='Price per Sqft', 
                linewidth=2, color='#2E8B57')
        ax2.set_ylabel('Price per Sqft ($)', color='#2E8B57')
        ax2.tick_params(axis='y', labelcolor='#2E8B57')
        
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    def _plot_revenue_expenses(self, df, ax):
        """Plot de l'évolution des recettes et dépenses"""
        ax.plot(df['Year'], df['Total_Revenue'], label='Total Revenue', 
               linewidth=2, color='#4169E1', alpha=0.8)
        ax.plot(df['Year'], df['Total_Expenses'], label='Total Expenses', 
               linewidth=2, color='#DC143C', alpha=0.8)
        
        ax.set_title('Revenue and Expenses Evolution (M$)', 
                    fontsize=12, fontweight='bold')
        ax.set_ylabel('Amount (M$)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_revenue_structure(self, df, ax):
        """Plot de la structure des recettes"""
        years = df['Year']
        width = 0.8
        
        bottom = np.zeros(len(years))
        categories = ['Property_Tax_Revenue', 'State_Federal_Funding', 'Business_Tax_Revenue', 'Other_Revenue']
        colors = ['#4169E1', '#2E8B57', '#DC143C', '#FF8C00']
        labels = ['Property Tax', 'Govt Funding', 'Business Tax', 'Other Revenue']
        
        for i, category in enumerate(categories):
            ax.bar(years, df[category], width, label=labels[i], bottom=bottom, color=colors[i])
            bottom += df[category]
        
        ax.set_title('Revenue Structure (M$)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Amount (M$)')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_rental_market(self, df, ax):
        """Plot du marché locatif"""
        ax.plot(df['Year'], df['Average_Rent'], label='Average Rent', 
               linewidth=2, color='#6A5ACD', alpha=0.8)
        
        ax.set_title('Rental Market Analysis', fontsize=12, fontweight='bold')
        ax.set_ylabel('Average Rent ($)', color='#6A5ACD')
        ax.tick_params(axis='y', labelcolor='#6A5ACD')
        ax.grid(True, alpha=0.3)
        
        ax2 = ax.twinx()
        ax2.plot(df['Year'], df['Rental_Vacancy_Rate'], label='Vacancy Rate', 
                linewidth=2, color='#DC143C', alpha=0.8)
        ax2.set_ylabel('Vacancy Rate (%)', color='#DC143C')
        ax2.tick_params(axis='y', labelcolor='#DC143C')
        
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    def _plot_regional_investments(self, df, ax):
        """Plot des investissements régionaux"""
        ax.plot(df['Year'], df['Tech_Investment'], label='Technology', 
               linewidth=2, color='#4169E1', alpha=0.8)
        ax.plot(df['Year'], df['Infrastructure_Investment'], label='Infrastructure', 
               linewidth=2, color='#2E8B57', alpha=0.8)
        ax.plot(df['Year'], df['Housing_Development_Investment'], label='Housing', 
               linewidth=2, color='#DC143C', alpha=0.8)
        ax.plot(df['Year'], df['Aerospace_Investment'], label='Aerospace', 
               linewidth=2, color='#FF8C00', alpha=0.8)
        
        ax.set_title('Regional Investments Distribution (M$)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Amount (M$)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_demography_income(self, df, ax):
        """Plot de la démographie et des revenus"""
        ax.plot(df['Year'], df['Population']/1000, label='Population', 
               linewidth=2, color='#4169E1', alpha=0.8)
        
        ax.set_title('Demography and Income Trends', fontsize=12, fontweight='bold')
        ax.set_ylabel('Population (Thousand)', color='#4169E1')
        ax.tick_params(axis='y', labelcolor='#4169E1')
        ax.grid(True, alpha=0.3)
        
        ax2 = ax.twinx()
        ax2.plot(df['Year'], df['Median_Income']/1000, label='Median Income', 
                linewidth=2, color='#DC143C', alpha=0.8)
        ax2.set_ylabel('Median Income (Thousand $)', color='#DC143C')
        ax2.tick_params(axis='y', labelcolor='#DC143C')
        
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    def _plot_debt_budget(self, df, ax):
        """Plot de la dette et de l'équilibre budgétaire"""
        ax.bar(df['Year'], df['Regional_Debt'], label='Regional Debt (M$)', 
              color='#4169E1', alpha=0.7)
        
        ax.set_title('Regional Debt and Budget Balance', fontsize=12, fontweight='bold')
        ax.set_ylabel('Debt (M$)', color='#4169E1')
        ax.tick_params(axis='y', labelcolor='#4169E1')
        ax.grid(True, alpha=0.3, axis='y')
        
        ax2 = ax.twinx()
        ax2.plot(df['Year'], df['Budget_Surplus_Deficit'], label='Budget Balance', 
                linewidth=3, color='#2E8B57')
        ax2.set_ylabel('Budget Balance (M$)', color='#2E8B57')
        ax2.tick_params(axis='y', labelcolor='#2E8B57')
        
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    def _plot_construction_development(self, df, ax):
        """Plot de la construction et du développement"""
        ax.bar(df['Year'], df['New_Construction_Permits'], label='Construction Permits', 
              color='#FF8C00', alpha=0.7)
        
        ax.set_title('Construction and Development Activity', fontsize=12, fontweight='bold')
        ax.set_ylabel('New Construction Permits', color='#FF8C00')
        ax.tick_params(axis='y', labelcolor='#FF8C00')
        ax.grid(True, alpha=0.3, axis='y')
        
        ax2 = ax.twinx()
        ax2.plot(df['Year'], df['Housing_Development_Investment'], label='Housing Investment', 
                linewidth=2, color='#2E8B57')
        ax2.set_ylabel('Housing Investment (M$)', color='#2E8B57')
        ax2.tick_params(axis='y', labelcolor='#2E8B57')
        
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    def _plot_sectorial_investments(self, df, ax):
        """Plot des investissements sectoriels"""
        years = df['Year']
        width = 0.8
        
        bottom = np.zeros(len(years))
        categories = ['Tech_Investment', 'Infrastructure_Investment', 
                     'Housing_Development_Investment', 'Green_Energy_Investment',
                     'Aerospace_Investment', 'Agricultural_Investment']
        
        colors = ['#4169E1', '#2E8B57', '#DC143C', '#20B2AA', '#FF8C00', '#8B4513']
        labels = ['Technology', 'Infrastructure', 'Housing', 'Green Energy', 'Aerospace', 'Agriculture']
        
        for i, category in enumerate(categories):
            ax.bar(years, df[category], width, label=labels[i], bottom=bottom, color=colors[i])
            bottom += df[category]
        
        ax.set_title('Sectorial Investments Distribution (M$)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Amount (M$)')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    def _generate_washington_insights(self, df):
        """Génère des insights analytiques adaptés au marché de Washington"""
        print(f"🌲 WASHINGTON REAL ESTATE INSIGHTS - {self.region}")
        print("=" * 65)
        
        # 1. Statistiques de base
        print("\n1. 📈 KEY STATISTICS:")
        avg_home_price = df['Median_Home_Price'].mean()
        avg_income = df['Median_Income'].mean()
        avg_rent = df['Average_Rent'].mean()
        price_to_income_ratio = avg_home_price / avg_income
        
        print(f"Average median home price: ${avg_home_price:,.0f}")
        print(f"Average median income: ${avg_income:,.0f}")
        print(f"Average rent: ${avg_rent:.0f}")
        print(f"Price-to-income ratio: {price_to_income_ratio:.1f}")
        
        # 2. Croissance immobilière
        print("\n2. 📊 REAL ESTATE GROWTH:")
        price_growth = ((df['Median_Home_Price'].iloc[-1] / 
                        df['Median_Home_Price'].iloc[0]) - 1) * 100
        population_growth = ((df['Population'].iloc[-1] / 
                             df['Population'].iloc[0]) - 1) * 100
        
        print(f"Home price growth ({self.start_year}-{self.end_year}): {price_growth:.1f}%")
        print(f"Population growth ({self.start_year}-{self.end_year}): {population_growth:.1f}%")
        
        # 3. Accessibilité du logement
        print("\n3. 🏠 HOUSING AFFORDABILITY:")
        current_price = df['Median_Home_Price'].iloc[-1]
        current_income = df['Median_Income'].iloc[-1]
        current_ratio = current_price / current_income
        
        affordability_status = "Critical" if current_ratio > 7 else "Severe" if current_ratio > 5 else "Moderate" if current_ratio > 3.5 else "Good"
        print(f"Current price-to-income ratio: {current_ratio:.1f} ({affordability_status})")
        
        # 4. Marché locatif
        print("\n4. 🏢 RENTAL MARKET:")
        current_vacancy = df['Rental_Vacancy_Rate'].iloc[-1]
        rent_growth = ((df['Average_Rent'].iloc[-1] / df['Average_Rent'].iloc[0]) - 1) * 100
        
        print(f"Current vacancy rate: {current_vacancy:.1f}%")
        print(f"Rent growth ({self.start_year}-{self.end_year}): {rent_growth:.1f}%")
        
        # 5. Spécificités régionales
        print(f"\n5. 🌟 {self.region.upper()} SPECIFICS:")
        print(f"Region type: {self.config['type']}")
        print(f"Specializations: {', '.join(self.config['specialites'])}")
        print(f"Major cities: {', '.join(self.config['major_cities'])}")
        print(f"Real estate segment: {self.config['segment_immobilier']}")
        
        # 6. Événements marquants du marché de Washington
        print("\n6. 📅 KEY WASHINGTON REAL ESTATE EVENTS:")
        print("• 2002-2006: Pre-crisis growth and development")
        print("• 2007-2009: Economic crisis - moderate impact")
        print("• 2010-2012: Market recovery and tech expansion")
        print("• 2012-2020: Major tech boom (Amazon, Microsoft)")
        print("• 2015-present: Rapid population growth")
        print("• 2020-2021: COVID-19 pandemic effects")
        print("• 2021-present: Housing supply challenges")
        print("• Ongoing: Green energy and sustainability focus")
        
        # 7. Recommandations stratégiques
        print("\n7. 💡 STRATEGIC RECOMMENDATIONS:")
        if "technologie" in self.config["specialites"]:
            print("• Support tech infrastructure and innovation")
            print("• Address housing affordability for tech workers")
        if "aérospatial" in self.config["specialites"]:
            print("• Diversify aerospace-dependent economy")
            print("• Support advanced manufacturing")
        if "agriculture" in self.config["specialites"]:
            print("• Invest in sustainable agriculture")
            print("• Develop value-added agricultural products")
        
        print("• Increase housing supply through smart growth")
        print("• Invest in transportation infrastructure")
        print("• Promote green building and sustainability")
        print("• Support workforce development programs")
        print("• Enhance quality of life amenities")

def main():
    """Fonction principale pour Washington"""
    # Liste des régions de Washington
    regions = ["Puget Sound", "Seattle Metro", "Spokane Area", "Olympic Peninsula", 
               "Tri-Cities", "Yakima Valley", "Vancouver Area"]
    
    print("🌲 WASHINGTON REAL ESTATE ANALYSIS - MAJOR REGIONS (2002-2025)")
    print("=" * 70)
    
    # Demander à l'utilisateur de choisir une région
    print("Available regions:")
    for i, region in enumerate(regions, 1):
        print(f"{i}. {region}")
    
    try:
        choice = int(input("\nSelect the region number to analyze: "))
        if choice < 1 or choice > len(regions):
            raise ValueError
        selected_region = regions[choice-1]
    except (ValueError, IndexError):
        print("Invalid choice. Defaulting to Puget Sound.")
        selected_region = "Puget Sound"
    
    # Initialiser l'analyseur
    analyzer = WashingtonRealEstateAnalyzer(selected_region)
    
    # Générer les données
    real_estate_data = analyzer.generate_financial_data()
    
    # Sauvegarder les données
    output_file = f'{selected_region.replace(" ", "_").lower()}_washington_data_2002_2025.csv'
    real_estate_data.to_csv(output_file, index=False)
    print(f"💾 Data saved: {output_file}")
    
    # Aperçu des données
    print("\n👀 Data preview:")
    print(real_estate_data[['Year', 'Population', 'Median_Home_Price', 'Home_Sales_Volume', 'Total_Revenue']].head())
    
    # Créer l'analyse
    print("\n📈 Creating Washington real estate analysis...")
    analyzer.create_financial_analysis(real_estate_data)
    
    print(f"\n✅ Analysis of {selected_region}, Washington completed!")
    print(f"📊 Period: {analyzer.start_year}-{analyzer.end_year}")
    print("🏠 Data: Demographics, real estate market, investments, regional economics")

if __name__ == "__main__":
    main()