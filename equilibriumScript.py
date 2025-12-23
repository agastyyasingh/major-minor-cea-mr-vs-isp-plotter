import numpy as np
import CoolProp.CoolProp as cool
import scipy.optimize as sp
import matplotlib.pyplot as plt
from rocketcea.cea_obj import CEA_Obj

#just trying to define as many constants as I can do avoid confusion later on
print('---Chemical Equilibrium Section---')
MWC = 12.01
MWH = 1.008
MWO2 = 32

cAtoms = 12
hAtoms = 26
o2Atoms = 18.5

MWCH = MWC * cAtoms + MWH * hAtoms
MR = float(input("Enter the Mixture Ratio: "))

equivalenceRatio = ((MWO2*o2Atoms) / (MWCH)) / (MR)

#this line is solely to get actual count of oxygen atoms
actualO2 = o2Atoms / equivalenceRatio

#these are the only working species after many guesses and checks
#takes the many H atoms, prioritizing H atoms, then O atoms, then finally C
selectedSpecies = np.array(["CO", "H2O", "H2"])

def chemicalEq(c, h, o):

    # I will try and maintain the order of C, H, O through the script
    moleArray = np.array([
        [1, 0, 0], #C
        [0, 2, 2], #H
        [1, 1, 0]  #O
    ])

    augmentedColumn = np.hstack(np.array([c, h, 2*o]))
    COMole, H2OMole, H2Mole = np.linalg.solve(moleArray, augmentedColumn)
    totalMoles = COMole + H2OMole + H2Mole

    COMoleFrac = COMole / totalMoles
    H2OMoleFrac = H2OMole / totalMoles
    H2MoleFrac = H2Mole / totalMoles


    return COMoleFrac, H2OMoleFrac, H2MoleFrac, COMole, H2OMole, H2Mole

[COMoleFrac, H2OMoleFrac, H2MoleFrac, COmole, H2Omole, H2mole] = chemicalEq(cAtoms, hAtoms, actualO2)
speciesMoleFracVec = [COMoleFrac, H2OMoleFrac, H2MoleFrac]
speciesMoleVec = [COmole, H2Omole, H2mole]

print(f"\nMole Fraction of CO: {COMoleFrac} \nMole Fraction of H2O: {H2OMoleFrac} \nMole Fraction of H2: {H2MoleFrac}")

speciesMWkg = [(MWC + MWO2/2)*0.001, (2*MWH + MWO2/2)*0.001, 2*MWH*0.001]
speciesMWg = [(MWC + MWO2/2), (2*MWH + MWO2/2), 2*MWH]

#conversion from mole frac to mass frac
totalMass = 0
for i in range(len(speciesMWkg)):
    totalMass += speciesMWkg[i] * speciesMoleFracVec[i]

speciesMolarMass = [speciesMWkg[i]*speciesMoleFracVec[i] for i in range(len(speciesMWkg))]
massFrac = [speciesMolarMass[i]/totalMass for i in range(len(speciesMWkg))]

[COmassFrac, H2OmassFrac, H2massFrac] = massFrac

#adiabatic flame temp
referenceTemp = 298.15 #K
chamberP = 2068427.184 #Pa
exitP = 68947.5728 #Pa


def adibaticFlameTemp(P):
    def deltaH(T):
        enthalpyRP = (cool.PropsSI("Hmolar", "T", T, "P", P, "n-Dodecane") -
                      cool.PropsSI("Hmolar", "T", referenceTemp, "P", P, "n-Dodecane"))
        enthalpyO2 = (cool.PropsSI("Hmolar", "T", T, "P", P, "Oxygen")
                      - cool.PropsSI("Hmolar", "T", referenceTemp, "P", P, "Oxygen")) * actualO2
        reactantEnthalpy = enthalpyRP + enthalpyO2

        enthalpyCO = (cool.PropsSI("Hmolar", "T", T, "P", P, "CarbonMonoxide")
                      - cool.PropsSI("Hmolar", "T", referenceTemp, "P", P, "CarbonMonoxide")) * COmole
        enthalpyH2O = (cool.PropsSI("Hmolar", "T", T, "P", P, "Water")
                       - cool.PropsSI("Hmolar", "T", referenceTemp, "P", P, "Water")) * H2Omole
        enthalpyH2 = (cool.PropsSI("Hmolar", "T", T, "P", P, "Hydrogen")
                      - cool.PropsSI("Hmolar", "T", referenceTemp, "P", P, "Hydrogen")) * H2mole
        productEnthalpy = enthalpyH2 + enthalpyH2O + enthalpyCO
        return productEnthalpy - reactantEnthalpy

    guessTemp = 1000
    flameT = sp.fsolve(deltaH, guessTemp)[0]
    return flameT

flameTemp = adibaticFlameTemp(chamberP)
print(f"Adiabatic Flame Temperature (K): {flameTemp}")



#chamber molecular weight
chamberWeight = sum(speciesMoleFracVec[i]*speciesMWg[i] for i in range(len(speciesMoleFracVec)))
print(f"Chamber Molecular Weight(g): {chamberWeight}")

#specific heat ratio
def shAtCPressure(T, P):
    co = cool.PropsSI('Cpmass', 'T', T, 'P', P, "CarbonMonoxide")
    h2o = cool.PropsSI('Cpmass', 'T', T, 'P', P, "Water")
    h2 = cool.PropsSI('Cpmass', 'T', T, 'P', P, "Hydrogen")
    return co + h2o + h2
CP = shAtCPressure(referenceTemp, exitP)

def shAtCVolume(T, P):
    co = cool.PropsSI('Cvmass', 'T', T, 'P', P, "CarbonMonoxide")
    h2o = cool.PropsSI('Cvmass', 'T', T, 'P', P, "Water")
    h2 = cool.PropsSI('Cvmass', 'T', T, 'P', P, "Hydrogen")
    return co + h2o + h2
CV = shAtCVolume(referenceTemp, exitP)

specificHeatRatio = CP/CV
print(f"Specific Heat Ratio: {specificHeatRatio}")

#exhaust mach number

def machNumber(M):
    return exitP/chamberP - (1 + ((specificHeatRatio-1)/2)*M**2)**(-specificHeatRatio/(specificHeatRatio-1))

guessMach = 2
exhaustMachNumber = sp.fsolve(machNumber, guessMach)[0]
print(f"Exhaust Mach Number: {exhaustMachNumber}")

#exhaust temperature

def exhaustTemperature(T):
    return T/flameTemp - (1 + ((specificHeatRatio-1)/2)*exhaustMachNumber**2)**-1

guessTemp = 2000
exhaustTemp = sp.fsolve(exhaustTemperature, guessTemp)[0]
print(f"Exhaust Temperature: {exhaustTemp}")

#exhaust velocity

R = 8.31446
speedOfSound = np.sqrt(specificHeatRatio*(R / (chamberWeight/1000))*exhaustTemp)
exhaustVelocity = speedOfSound * exhaustMachNumber
print(f"Exhaust Velocity: {exhaustVelocity}")

#specific impulse

g = 9.8
specificImpulse  = exhaustVelocity/g
print(f"Specific Impulse: {specificImpulse}")

'''session notes
for chamber molecular weight --> maximize exhaust velocity
grams CO / moles mix *repeat for each species and sum*

specific heat ratio --> Cp / Cv --> should be around 1 ish
get Cp and Cv from CoolProp
delta h = change in enthalpy
delta u = change in internal energy

adiabatic = assumes no heat transfer (q = 0)
isentropic = 100% efficiency in a system means zero change in entropy
    use eq #6 for exhaust Mach number (frozen flow)
    
R = R-bar /MW

exit velocity  = mach number * speed of sound

mass specific impulse => exit velocity = impulse * 9.8
higher impulse means more efficiency

equilibrium = no change with regard to space and time

'''
print('\n--- Contour Section ---')
#plot of Isp vs MR graph (solving for optimal MR)

rocket = CEA_Obj(oxName= 'LOX', fuelName='RP-1')
thrust = 2500 #lbf
chamberP = 300 #psia
exitP = 10 #psia
MR = np.linspace(2, 3, 800)
Isp = np.zeros((3, len(MR)))

for i, mc in enumerate(MR):
    eps_eq = rocket.get_eps_at_PcOvPe(chamberP, mc, chamberP / exitP)
    val = rocket.estimate_Ambient_Isp(chamberP, mc, eps_eq, exitP, 1, 1)
    Isp[0, i] = float(np.atleast_1d(val)[0])

maxIndex = np.argmax(Isp[0, :])
maxVal = Isp[0, maxIndex]
optimalMR = MR[maxIndex]
print(f"Optimal MR: {optimalMR}")

#specific impulses

vacuumIsp = rocket.get_Isp(Pc = chamberP, MR = optimalMR, frozen = 0)
expansionCoe = rocket.get_eps_at_PcOvPe(chamberP, optimalMR, chamberP / exitP)
ambientIsp = rocket.estimate_Ambient_Isp(Pc = chamberP, MR = optimalMR, eps = expansionCoe, frozen = 0)

vacuumIsp = float(np.atleast_1d(vacuumIsp)[0])
ambientIsp = float(np.atleast_1d(ambientIsp)[0])

print(f"Vacuum Isp: {vacuumIsp}")
print(f"Ambient Isp: {ambientIsp}")

#characteristic velocity

cstarEfficiency = 0.92
idealCStar = rocket.get_Cstar(Pc = chamberP, MR = optimalMR)
realCStar = float(np.atleast_1d(idealCStar)[0]) * cstarEfficiency
print(f"Characteristic Velocity: {realCStar}")

#thrust coefficient

thrustCoefficient = rocket.getFrozen_PambCf(Pc = chamberP, MR = optimalMR, eps = expansionCoe, Pamb = exitP)
thrustCoefficient = float(np.atleast_1d(thrustCoefficient)[0])
print(f"Thrust Coefficient: {thrustCoefficient}")

#mass flow rate
#lbf/s
massFlowRate = thrust / ambientIsp
print(f"Mass Flow Rate: {massFlowRate}")

#throat area
#ft^2
throatArea = ((realCStar * massFlowRate) / (chamberP * 32.174))/ 144
print(f"Throat Area: {throatArea}")

#expansion ratio
expansionRatio = (1/exhaustMachNumber) * ((2/(specificHeatRatio + 1)) *
                                           (1 + ((specificHeatRatio-1)/2)*(exhaustMachNumber)**2))**((specificHeatRatio+1)/(2*(specificHeatRatio-1)))
print(f"Expansion Ratio: {expansionRatio}")

#chamber length
# ft
#lStar = rocket.get_Chamber_MolWt_gamma(Pc = chamberP, MR = optimalMR, eps = expansionCoe)
#lStar = float(np.atleast_1d(lStar)[0]) * 0.0254
lStar = 0.4
chamberLength = lStar / expansionRatio
print(f"Chamber Length: {chamberLength}")

#actual plot
plt.figure()
plt.plot(MR, Isp[0, :])
plt.plot(optimalMR, maxVal, 'r*', label = f'Optimal MR: {optimalMR:.3f}')
plt.grid(True)
plt.title("Isp vs. MR (NFZ = 2)")
plt.xlabel("MR")
plt.ylabel("Isp")
plt.xlabel("MR")
plt.legend()
plt.show()






