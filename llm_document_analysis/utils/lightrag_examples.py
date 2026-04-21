"""
Module with custom examples for LightRAG.
"""

entity_extraction_examples = [
    """<Entity_types>
["Person","Creature","Organization","Location","Event","Concept","Method","Content","Data","Artifact","NaturalObject"]

<Input Text>
```
At the World Athletics Championship in Tokyo, Noah Carter broke the 100m sprint record using cutting-edge carbon-fiber spikes.
```

<Output>
entity{tuple_delimiter}World Athletics Championship{tuple_delimiter}event{tuple_delimiter}The World Athletics Championship is a global sports competition featuring top athletes in track and field.
entity{tuple_delimiter}Tokyo{tuple_delimiter}location{tuple_delimiter}Tokyo is the host city of the World Athletics Championship.
entity{tuple_delimiter}Noah Carter{tuple_delimiter}person{tuple_delimiter}Noah Carter is a sprinter who set a new record in the 100m sprint at the World Athletics Championship.
entity{tuple_delimiter}100m Sprint Record{tuple_delimiter}category{tuple_delimiter}The 100m sprint record is a benchmark in athletics, recently broken by Noah Carter.
entity{tuple_delimiter}Carbon-Fiber Spikes{tuple_delimiter}equipment{tuple_delimiter}Carbon-fiber spikes are advanced sprinting shoes that provide enhanced speed and traction.
entity{tuple_delimiter}World Athletics Federation{tuple_delimiter}organization{tuple_delimiter}The World Athletics Federation is the governing body overseeing the World Athletics Championship and record validations.
relation{tuple_delimiter}World Athletics Championship{tuple_delimiter}Tokyo{tuple_delimiter}event location, international competition{tuple_delimiter}The World Athletics Championship is being hosted in Tokyo.
relation{tuple_delimiter}Noah Carter{tuple_delimiter}100m Sprint Record{tuple_delimiter}athlete achievement, record-breaking{tuple_delimiter}Noah Carter set a new 100m sprint record at the championship.
relation{tuple_delimiter}Noah Carter{tuple_delimiter}Carbon-Fiber Spikes{tuple_delimiter}athletic equipment, performance boost{tuple_delimiter}Noah Carter used carbon-fiber spikes to enhance performance during the race.
relation{tuple_delimiter}Noah Carter{tuple_delimiter}World Athletics Championship{tuple_delimiter}athlete participation, competition{tuple_delimiter}Noah Carter is competing at the World Athletics Championship.
{completion_delimiter}

""",  # noqa: E501
    """<Entity_types>
["Device","Vendor","Concept","Method","Data","Interface","Feature","Register","Procedure","Pin"]

<Input Text>
```
W25M02GV

9.2 Operating Ranges

| PARAMETER                      |        |                 |                 | SPEC   | SPEC   | UNIT   |
|--------------------------------|--------|-----------------|-----------------|--------|--------|--------|
|                                | SYMBOL | CONDITIONS      |                 | MIN    | MAX    |        |
| Supply Voltage (1)             | VCC    | F R = 133MHz,   | fR = 50MHz      | 3.0    | 3.6    | V      |
| Supply Voltage (1)             | VCC    | F R = 104MHz,   | fR = 50MHz      | 2.7    | 3.0    | V      |
| Ambient Temperature, Operating | TA     | Industrial      | Industrial      | -40    | +85    | °C     |
|                                | TA     | Industrial Plus | Industrial Plus | -40    | +105   | °C     |
```

<Output>
entity{tuple_delimiter}3.0 to 3.6 V Supply Voltage{tuple_delimiter}data{tuple_delimiter}The W25M02GV has a supply voltage (VCC) range of 3.0 to 3.6 V in F R = 133MHz condition.
entity{tuple_delimiter}2.7 to 3.0 V Supply Voltage{tuple_delimiter}data{tuple_delimiter}The W25M02GV has a supply voltage (VCC) range of 2.7 to 3.0 V in F R = 104MHz condition.
entity{tuple_delimiter}-40 to +85 °C Ambient Temperature{tuple_delimiter}data{tuple_delimiter}The W25M02GV has an ambient operating temperature (TA) range of -40 to +85 °C in the Industrial version.
entity{tuple_delimiter}-40 to +105 °C Ambient Temperature{tuple_delimiter}data{tuple_delimiter}The W25M02GV has an ambient operating temperature (TA) range of -40 to +105 °C in the Industrial Plus version.
{completion_delimiter}

""",  # noqa: E501
    """<Entity_types>
["Device","Vendor","Concept","Method","Data","Interface","Feature","Register","Procedure","Pin"]

<Input Text>
```
The ADT7476 controller is a thermal monitor and multiple PWM fan controller for noise-sensitive or power-sensitive applications requiring active system cooling.

The ADT7476 can drive a fan using either a low or high frequency drive signal and can monitor the temperature of up to two remote sensor diodes plus its own internal temperature.

The part also measures and controls the speed of up to four fans, so the fans operate at the lowest possible speed for minimum acoustic noise.

The ADT7476 also provides critical thermal protection to the system using the bidirectional THERM pin as an output to prevent system or component overheating.
```

<Output>
entity{tuple_delimiter}ADT7476{tuple_delimiter}device{tuple_delimiter}The ADT7476 controller is a thermal monitor and multiple PWM fan controller for noise-sensitive or power-sensitive applications.
entity{tuple_delimiter}Active system cooling{tuple_delimiter}concept{tuple_delimiter}Active system cooling is a heat-reducing mechanism in electronic devices.
entity{tuple_delimiter}Fan control{tuple_delimiter}feature{tuple_delimiter}Fan control is a feature of electronic components which control the speed of fans.
entity{tuple_delimiter}Thermal monitoring{tuple_delimiter}feature{tuple_delimiter}Thermal monitoring is a feature of electronic components which measure external and/or internal temperature.
entity{tuple_delimiter}Noise control{tuple_delimiter}feature{tuple_delimiter}Noise control is a feature of electronic components which aims to minimize noise emitted by the system.
entity{tuple_delimiter}Critical thermal protection{tuple_delimiter}feature{tuple_delimiter}Critical thermal protection is a feature of thermal monitors that prevents the system or component from overheating.
entity{tuple_delimiter}THERM{tuple_delimiter}pin{tuple_delimiter}THERM is a bidirectional pin used for critical thermal protection.
relation{tuple_delimiter}ADT7476{tuple_delimiter}Active system cooling{tuple_delimiter}device application{tuple_delimiter}The ADT476 can be used in active system cooling.
relation{tuple_delimiter}ADT7476{tuple_delimiter}Fan control{tuple_delimiter}device feature{tuple_delimiter}The ADT476 measures and controls the speed of up to four fans.
relation{tuple_delimiter}ADT7476{tuple_delimiter}Thermal monitoring{tuple_delimiter}device feature{tuple_delimiter}The ADT476 can monitor the temperature of up to two remote sensor diodes plus its own internal temperature.
relation{tuple_delimiter}ADT7476{tuple_delimiter}Noise control{tuple_delimiter}device feature{tuple_delimiter}The ADT476 can minimize acoustic noise by controlling the speed of up to four fans.
relation{tuple_delimiter}ADT7476{tuple_delimiter}Critical thermal protection{tuple_delimiter}device feature{tuple_delimiter}The ADT476 provides critical thermal protection as a thermal monitor.
relation{tuple_delimiter}THERM{tuple_delimiter}Critical thermal protection{tuple_delimiter}pin assignment{tuple_delimiter}The THERM pin is used as an output for critical thermal protection.
relation{tuple_delimiter}ADT7476{tuple_delimiter}THERM{tuple_delimiter}device structure{tuple_delimiter}The ADT7476 controller has a THERM pin.
{completion_delimiter}

""",  # noqa: E501
]
